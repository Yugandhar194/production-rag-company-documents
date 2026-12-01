"""Permission-aware document ingestion and hybrid semantic/BM25 retrieval."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from config import *

SUPPORTED={".pdf",".docx",".txt",".md"}

def read_document(path: Path) -> str:
    if path.suffix.lower()==".pdf":
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(str(path)).pages)
    if path.suffix.lower()==".docx":
        from docx import Document
        d=Document(str(path))
        return "\n".join([p.text for p in d.paragraphs]+[" | ".join(c.text for c in r.cells) for t in d.tables for r in t.rows])
    return path.read_text(encoding="utf-8")

def load_acl(path: Path) -> dict:
    sidecar=path.with_suffix(path.suffix+".meta.json")
    try:
        value=json.loads(sidecar.read_text(encoding="utf-8"))
        return value if isinstance(value,dict) else {"allowed_roles":["executive"]}
    except Exception:
        return {"allowed_roles":["executive"]}

def structure_aware_chunks(text: str, max_chars: int=1200) -> list[dict]:
    sections=[]; headings=[]; body=[]
    def flush():
        if body:
            sections.append((" > ".join(headings) or "Document","\n".join(body).strip())); body.clear()
    for line in text.splitlines():
        m=re.match(r"^(#{1,6})\s+(.+)",line)
        if m:
            flush(); level=len(m.group(1)); headings=headings[:level-1]+[m.group(2).strip()]
        else: body.append(line)
    flush()
    if not sections and text.strip(): sections=[("Document",text.strip())]
    out=[]
    for heading,content in sections:
        paras=re.split(r"\n\s*\n",content); current=""
        for para in paras:
            para=para.strip()
            if not para: continue
            if current and len(current)+len(para)+2>max_chars:
                out.append({"heading_path":heading,"content":current}); current=""
            if len(para)>max_chars:
                if current: out.append({"heading_path":heading,"content":current}); current=""
                out.extend({"heading_path":heading,"content":para[i:i+max_chars]} for i in range(0,len(para),max_chars))
            else: current=(current+"\n\n"+para).strip()
        if current: out.append({"heading_path":heading,"content":current})
    return out

class RAGPipeline:
    def __init__(self,data_dir:Path=DATA_DIR,persist_dir:Path=CHROMA_DIR):
        self.data_dir=Path(data_dir); self.persist_dir=Path(persist_dir)
        self.client=chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection=self.client.get_or_create_collection(COLLECTION_NAME,metadata={"hnsw:space":"cosine"})
        self.model=SentenceTransformer(EMBEDDING_MODEL); self.rows=[]

    @staticmethod
    def tokens(s): return re.findall(r"[a-z0-9$%.]+",s.lower())

    def ingest(self,reset=True):
        if reset:
            try: self.client.delete_collection(COLLECTION_NAME)
            except Exception: pass
            self.collection=self.client.get_or_create_collection(COLLECTION_NAME,metadata={"hnsw:space":"cosine"})
        rows=[]
        for path in sorted(self.data_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED: continue
            raw=read_document(path)
            if not raw.strip(): continue
            meta=load_acl(path); allowed=allowed_roles_for(meta)
            doc_id=str(meta.get("doc_id") or path.stem)
            for i,ch in enumerate(structure_aware_chunks(raw)):
                rows.append({"id":f"{doc_id}:{i}","text":ch["content"],"metadata":{
                    "doc_id":doc_id,"title":str(meta.get("title") or path.stem),
                    "department":str(meta.get("department") or path.parent.name),
                    "heading_path":ch["heading_path"],"chunk_index":i,
                    "allowed_roles":json.dumps(allowed),"source_file":path.name}})
        if not rows: raise RuntimeError(f"No supported documents under {self.data_dir}")
        vectors=self.model.encode([r["text"] for r in rows],normalize_embeddings=True).tolist()
        for start in range(0,len(rows),400):
            batch=rows[start:start+400]
            self.collection.add(ids=[r["id"] for r in batch],documents=[r["text"] for r in batch],
                metadatas=[r["metadata"] for r in batch],embeddings=vectors[start:start+400])
        self.rows=rows
        self.persist_dir.mkdir(parents=True,exist_ok=True)
        (self.persist_dir/"bm25_corpus.json").write_text(json.dumps(rows),encoding="utf-8")
        return len(rows)

    def _load_rows(self):
        if not self.rows:
            f=self.persist_dir/"bm25_corpus.json"
            if not f.exists(): raise RuntimeError("Run ingestion before querying.")
            self.rows=json.loads(f.read_text(encoding="utf-8"))

    @staticmethod
    def _allowed(meta,role):
        try: roles=json.loads(meta.get("allowed_roles","[\"executive\"]"))
        except Exception: roles=["executive"]
        return isinstance(roles,list) and role in roles

    def search(self,question,user_role,top_k=TOP_K):
        self._load_rows()
        authorized=[r for r in self.rows if self._allowed(r["metadata"],user_role)]
        if not authorized: return []
        ids=sorted({r["metadata"]["doc_id"] for r in authorized})
        qv=self.model.encode([question],normalize_embeddings=True).tolist()[0]
        sem=self.collection.query(query_embeddings=[qv],n_results=min(max(top_k*5,top_k),self.collection.count()),
            where={"doc_id":{"$in":ids}},include=["documents","metadatas","distances"])
        combined={}
        for rank,(cid,doc,meta,dist) in enumerate(zip(sem["ids"][0],sem["documents"][0],sem["metadatas"][0],sem["distances"][0]),1):
            if self._allowed(meta,user_role):
                combined[cid]={"id":cid,"text":doc,"metadata":meta,"semantic_score":1-float(dist),
                    "keyword_score":0.0,"rrf_score":1/(RRF_K+rank)}
        bm=BM25Okapi([self.tokens(r["text"]) for r in authorized]); scores=bm.get_scores(self.tokens(question))
        for rank,idx in enumerate(sorted(range(len(authorized)),key=lambda i:scores[i],reverse=True),1):
            if scores[idx]<=0: continue
            row=authorized[idx]; cid=row["id"]
            item=combined.setdefault(cid,{"id":cid,"text":row["text"],"metadata":row["metadata"],
                "semantic_score":0.0,"keyword_score":0.0,"rrf_score":0.0})
            item["keyword_score"]=float(scores[idx]); item["rrf_score"]+=1/(RRF_K+rank)
        return sorted(combined.values(),key=lambda x:x["rrf_score"],reverse=True)[:top_k]

def main():
    p=argparse.ArgumentParser(); p.add_argument("--ingest",action="store_true"); p.add_argument("--data-dir",default=str(DATA_DIR))
    a=p.parse_args()
    if a.ingest: print(f"Indexed {RAGPipeline(data_dir=Path(a.data_dir)).ingest()} chunks.")
    else: p.print_help()
if __name__=="__main__": main()
