"""Ground-truth-evidence ablation: judge the claim on the fact-checker's own evidence.

Replaces the retrieval pipeline with the evidence a human fact-checker actually
found, to establish what the judge could achieve if retrieval were perfect.

VeriTaS-scoped, and lives here rather than under ``mafc/eval/`` for two reasons:
findings are tagged by the three VeriTaS integrity components, and the inputs
(``article_content``, ``rectified``, ``original_claim``) are VeriTaS claim fields.
Nothing here imports the benchmark, so the extraction half would port to another
fact-check dataset — but the aspect vocabulary would have to be revisited first.

Two steps, one script each under ``scripts/ablations/gt_evidence/``:
extraction (article → source-attributed findings) then judging (claim + findings
→ label). See that directory's README for the reproduction commands.
"""

from mafc.eval.veritas.gt_evidence.assembly import MODES, ConsultFactCheckArticle, build_evidences
from mafc.eval.veritas.gt_evidence.extractor import GroundTruthEvidenceExtractor, strip_media_tokens
from mafc.eval.veritas.gt_evidence.models import (
    GroundTruthEvidence,
    GroundTruthItem,
    load_gt_evidence,
    save_gt_evidence,
)

__all__ = [
    "MODES",
    "ConsultFactCheckArticle",
    "GroundTruthEvidence",
    "GroundTruthEvidenceExtractor",
    "GroundTruthItem",
    "build_evidences",
    "load_gt_evidence",
    "save_gt_evidence",
    "strip_media_tokens",
]
