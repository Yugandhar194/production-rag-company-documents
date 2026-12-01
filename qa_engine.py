"""Grounded Q&A with citations, refusal behavior and audit traces."""
from __future__ import annotations
import argparse,json,os,re,time,uuid
from pathlib import Path
from config import ROLES,TRACE_DIR
from rag_pipeline import RAGPipeline

REFUSAL="I don't have enough information to answer that."

class QAEngine:
    def __init__(self,pipeline=None,trace_dir=TRACE_DIR,openai_client=None,model=None):
        self.pipeline=pipeline or RAGPipeline()
        self.trace_dir=Path(trace_dir); self.trace_dir.mkdir(parents=True,exist_ok=True)
        self.model=model or os.getenv("OPENAI_MODEL","gpt-4o-mini")
        self.client=openai_client
        if self.client is None and os.getenv("OPENAI_API_KEY"):
            from openai import OpenAI
            self.client=OpenAI()

    def _messages(self,q,chunks):
        context="\n\n".join(f"[{i}] {c['metadata']['doc_id']} / {c['id']}\n{c['text']}" for i,c in enumerate(chunks,1))
        return [{"role":"system","content":("Answer only from authorized context. Cite every factual claim using [n]. "
            f"If evidence is insufficient, reply exactly: {REFUSAL} Never speculate.")},
            {"role":"user","content":f"Question: {q}\n\nAuthorized context:\n{context}"}]

    def answer_question(self,question,user_role):
        trace_id="tr_"+uuid.uuid4().hex[:12]; start=time.perf_counter(); stages={}
        if user_role not in ROLES:
            result={"question":question,"user_role":user_role,"answer":REFUSAL,"citations":[],"grounded":False,"trace_id":trace_id}
            self._trace(trace_id,{**result,"access_filters":{"decision":"deny_unknown_role"},"retrieved_chunks":[],"prompt":None,"latency_ms":{}})
            return result
        t=time.perf_counter(); retrieved=self.pipeline.search(question,user_role,5)
        stages["retrieval"]=round((time.perf_counter()-t)*1000,2)
        terms={x for x in re.findall(r"[a-z0-9]+",question.lower()) if len(x)>3}
        chunks=[c for c in retrieved if c["semantic_score"]>=0.55 or
            (c["semantic_score"]>=0.32 and terms.intersection(self.pipeline.tokens(c["text"]))) or
            (c["keyword_score"]>0 and terms.intersection(self.pipeline.tokens(c["text"])))]
        if not chunks: answer=REFUSAL; citations=[]; grounded=False; prompt=None
        else:
            prompt=self._messages(question,chunks)
            t=time.perf_counter()
            if self.client:
                response=self.client.chat.completions.create(model=self.model,temperature=0,messages=prompt)
                answer=response.choices[0].message.content.strip()
            else: answer=chunks[0]["text"].strip()+" [1]"
            stages["generation"]=round((time.perf_counter()-t)*1000,2)
            refs={int(x) for x in re.findall(r"\[(\d+)\]",answer)}
            if answer==REFUSAL or not refs or any(x<1 or x>len(chunks) for x in refs):
                answer=REFUSAL; citations=[]; grounded=False
            else:
                citations=[{"ref":i,"doc_id":c["metadata"]["doc_id"],"title":c["metadata"]["title"],
                    "chunk_id":c["id"],"excerpt":c["text"][:500]} for i,c in enumerate(chunks,1) if i in refs]
                grounded=bool(citations)
        stages["total"]=round((time.perf_counter()-start)*1000,2)
        result={"question":question,"user_role":user_role,"answer":answer,"citations":citations,"grounded":grounded,"trace_id":trace_id}
        trace={**result,"access_filters":{"user_role":user_role,"acl_applied_inside_retrieval":True},
            "retrieved_chunks":[{"chunk_id":c["id"],"doc_id":c["metadata"]["doc_id"],"semantic_score":c["semantic_score"],
                "keyword_score":c["keyword_score"],"rrf_score":c["rrf_score"]} for c in retrieved],
            "prompt":prompt if self.client else "Deterministic local extractive mode; no external LLM prompt sent","latency_ms":stages}
        self._trace(trace_id,trace); return result

    def _trace(self,trace_id,payload):
        (self.trace_dir/f"{trace_id}.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")

def main():
    p=argparse.ArgumentParser(); p.add_argument("--question",required=True); p.add_argument("--role",required=True); a=p.parse_args()
    print(json.dumps(QAEngine().answer_question(a.question,a.role),indent=2))
if __name__=="__main__": main()
