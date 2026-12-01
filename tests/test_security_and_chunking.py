import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from config import allowed_roles_for
from rag_pipeline import structure_aware_chunks,RAGPipeline

def test_missing_acl_defaults_to_executive_only():
 assert allowed_roles_for({})==["executive"]

def test_malformed_acl_defaults_to_executive_only():
 assert allowed_roles_for({"allowed_roles":["everyone"]})==["executive"]

def test_heading_path_is_attached_to_chunks():
 chunks=structure_aware_chunks("# Travel Policy\n## Meals\nDaily meal cap is $75.")
 assert chunks[0]["heading_path"]=="Travel Policy > Meals"
 assert "$75" in chunks[0]["content"]

def test_acl_is_checked_before_candidate_is_returned():
 meta={"allowed_roles":'["finance_manager","executive"]'}
 assert not RAGPipeline._allowed(meta,"intern")
 assert RAGPipeline._allowed(meta,"finance_manager")
