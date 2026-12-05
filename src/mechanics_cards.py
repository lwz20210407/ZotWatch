"""Elicit/SciSpace-style deterministic mechanics parameter & reproducibility card extraction.

Extracts structured applicability pills directly from title + abstract + verified metadata
without LLM hallucination:
  - material: Alloy family + AM/processing/heat-treatment condition
  - rate_temp: Quantitative strain-rate & temperature envelopes / dynamic apparatus
  - stress_state: Stress triaxiality, Lode angle, biaxial/shear/non-proportional regimes
  - model: Constitutive/fracture criteria + inverse calibration method (DIC/VFM/FEMU/PINN)
  - solver: FE code, user subroutine (VUMAT/UMAT/MAT_224/GISSMO), mesh regularization & impact test
  - open_data: Verified public code/dataset indicators (GitHub, Zenodo, Mendeley Data, subroutine)
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List

from .models import RankedWork

ALLOY_PATTERNS = (
    ("Ti-6Al-4V / TC4", re.compile(r"\b(?:ti[-\s]?6al[-\s]?4v|ti64|tc4|grade\s*(?:5|23))\b", re.I)),
    ("钛合金", re.compile(r"\b(?:ti[-\s]?6242|ti[-\s]?5553|tc11|tc18|tc21|ta15|cp[-\s]?ti|titanium\s+alloy)\b|钛合金", re.I)),
    ("高强钢/装甲钢", re.compile(r"\b(?:dp\s*(?:600|780|800|980|1000|1180)|qp\s*(?:980|1180)|q(?:690|890|960)|4340|30crmnsia|42crmo|maraging|armou?r\s+steel|high[-\s]strength\s+steel|twip|trip|dh\s*\d{3,4})\b|高强钢|装甲钢", re.I)),
    ("不锈钢 (316L/304L)", re.compile(r"\b(?:316l|304l?|17[-\s]4\s*ph|15[-\s]5\s*ph|stainless\s+steel)\b|不锈钢", re.I)),
    ("铝合金", re.compile(r"\b(?:(?:aa\s*|a(?=\d))(?:2024|2195|5083|5182|5754|6016|6061|6063|6082|7050|7075)|al[-\s]?(?:mg|si|cu|zn)|alumin(?:i)?um\s+alloy)\b|铝合金", re.I)),
    ("高温合金 (IN718/GH4169)", re.compile(r"\b(?:inconel\s*(?:718|625)|in\s*718|gh\s*4169|haynes|nickel[-\s]based\s+superalloy)\b|高温合金", re.I)),
    ("高熵/中熵合金", re.compile(r"\b(?:high[-\s]entropy\s+alloy|medium[-\s]entropy\s+alloy|cocrfemnni|cocrni)\b|高熵合金|中熵合金", re.I)),
    ("镁/铜/难熔金属", re.compile(r"\b(?:az31b?|zk60|magnesium\s+alloy|ofhc\s+copper|tantalum|tungsten\s+heavy\s+alloy)\b|镁合金|钨合金", re.I)),
)

PROCESS_PATTERNS = (
    ("LPBF/SLM", re.compile(r"\b(?:lpbf|l[-\s]pbf|pbf[-\s]lb|slm|dmls|selective\s+laser\s+melting|laser\s+powder\s+bed\s+fusion)\b|选区激光熔化|激光粉末床", re.I)),
    ("DED/WAAM", re.compile(r"\b(?:ded|waam|lded|directed\s+energy\s+deposition|wire\s+arc\s+additive)\b|定向能量沉积|电弧增材", re.I)),
    ("EBM", re.compile(r"\b(?:ebm|pbf[-\s]eb|electron\s+beam\s+melting)\b|电子束选区熔化", re.I)),
    ("As-built", re.compile(r"\bas[-\s]built\b|沉积态|成形态", re.I)),
    ("HIP", re.compile(r"\b(?:hot\s+isostatic\s+pressing|(?-i:HIP)|hip(?:ped|ed))\b|热等静压", re.I)),
    ("热处理/退火", re.compile(r"\b(?:anneal(?:ed|ing)|heat[-\s]treat(?:ed|ment)|aging|solution[-\s]treated)\b|退火|热处理|固溶", re.I)),
)

MODEL_PATTERNS = (
    ("MAT_224", re.compile(r"\b(?:mat[_\s-]?224|tabulated\s+johnson[-\s]cook)\b", re.I)),
    ("GISSMO", re.compile(r"\bgissmo\b", re.I)),
    ("CrachFEM", re.compile(r"\b(?:crachfem|crashfem)\b", re.I)),
    ("MMC", re.compile(r"\b(?:modified\s+mohr[-\s]coulomb|mohr[-\s]coulomb|\bmmc\b)\b", re.I)),
    ("Hosford-Coulomb", re.compile(r"\bhosford[-\s]coulomb\b", re.I)),
    ("Lou-Huh/Yoon", re.compile(r"\b(?:lou[-\s]huh|lou[-\s]yoon|df201[246])\b", re.I)),
    ("GTN/Gurson", re.compile(r"\b(?:gtn|gurson(?:[-\s]tvergaard[-\s]needleman)?)\b", re.I)),
    ("Johnson-Cook", re.compile(r"\bjohnson[-\s]cook\b", re.I)),
    ("Bai-Wierzbicki", re.compile(r"\bbai[-\s]wierzbicki\b", re.I)),
    ("CPB06/Yld/Hill", re.compile(r"\b(?:cpb06|yld200[04][-\s]?\d*d?|yld91|hill\s*'?48|barlat)\b", re.I)),
    ("非关联流动(NAFR)", re.compile(r"\bnon[-\s]associated\s+flow\b|非关联流动|非关联塑性", re.I)),
    ("R-K/Z-A", re.compile(r"\b(?:rusinek[-\s]klepaczko|zerilli[-\s]armstrong|steinberg[-\s]guinan|preston[-\s]tonks[-\s]wallace)\b", re.I)),
    ("CDM/Lemaitre", re.compile(r"\b(?:lemaitre|continuum\s+damage\s+mechanics|bonora)\b", re.I)),
    ("EUCLID/ICNN/PINN", re.compile(r"\b(?:euclid|input\s+convex\s+neural|icnn|physics[-\s]informed\s+neural|\bpinn\b|neural\s+network[-\s]based\s+(?:constitutive|plasticity|hardening|yield))\b", re.I)),
    ("相场断裂", re.compile(r"\bphase[-\s]field\s+(?:fracture|damage|model)\b|相场断裂", re.I)),
    ("晶体塑性", re.compile(r"\bcrystal\s+plasticity\b|\bcpfem\b|晶体塑性", re.I)),
)

CALIB_PATTERNS = (
    ("DIC", re.compile(r"\b(?:digital\s+image\s+correlation|\bdic\b|stereo[-\s]dic|\bidic\b)\b|数字图像相关", re.I)),
    ("VFM", re.compile(r"\b(?:virtual\s+fields\s+method|\bvfm\b)\b|虚场法", re.I)),
    ("FEMU", re.compile(r"\b(?:finite\s+element\s+model\s+updating|\bfemu\b|inverse\s+identification|inverse\s+calibration)\b|有限元反演|反演标定", re.I)),
    ("4D-CT/原位XCT", re.compile(r"\b(?:in[-\s]situ\s+(?:x[-\s]ray\s+)?tomography|synchrotron\s+tomography|xct|micro[-\s]ct)\b", re.I)),
)

SOLVER_PATTERNS = (
    ("LS-DYNA", re.compile(r"\bls[-\s]?dyna\b", re.I)),
    ("Abaqus", re.compile(r"\babaqus\b", re.I)),
    ("VUMAT", re.compile(r"\bvumat\b", re.I)),
    ("UMAT", re.compile(r"\bumat(?:41)?\b", re.I)),
    ("非局部/网格正则化", re.compile(r"\b(?:non[-\s]?local|mesh\s+(?:regulariz|objectiv|dependen|sensitiv)|characteristic\s+length)\b|非局部|网格正则化|网格客观性", re.I)),
    ("弹道侵彻验证", re.compile(r"\b(?:ballistic\s+(?:limit|impact|perforation)|residual\s+velocity|\bv50\b|projectile\s+impact)\b|弹道极限|剩余速度|侵彻验证", re.I)),
)

OPEN_CODE_PATTERNS = (
    ("GitHub 开源代码", re.compile(r"github\.com/|gitlab\.com/|\bopen[-\s]source\s+(?:code|subroutine|vumat|umat|software)\b|\bcode\s+is\s+(?:publicly\s+|freely\s+)?available\b", re.I)),
    ("Zenodo/公开数据集", re.compile(r"zenodo\.org|10\.5281/zenodo|data\.mendeley\.com|10\.17632/|figshare\.com|osf\.io|\bdata(?:set)?\s+is\s+publicly\s+available\b", re.I)),
    ("附子程序实现", re.compile(r"\b(?:subroutine|vumat|umat)\s+is\s+(?:provided|available|shared)\b", re.I)),
)

RATE_RANGE_RE = re.compile(
    r"(?:strain\s+rates?\s+(?:from|between|of|ranging\s+from)?\s*)?"
    r"((?:10\s*[\^⁻-]?\s*[−-]?\d+|0\.0+\d+|\d+(?:\.\d+)?(?:\s*[×x]\s*10\s*[\^⁻-]?\s*[−-]?\d+)?)"
    r"\s*(?:to|–|—|-|~)\s*"
    r"(?:10\s*[\^⁻-]?\s*\+?\d+|\d[\d,]*(?:\.\d+)?(?:\s*[×x]\s*10\s*[\^⁻-]?\s*\+?\d+)?)"
    r"\s*s\s*(?:[\^⁻-]\s*1|⁻¹|-1))",
    re.I,
)
TEMP_RANGE_RE = re.compile(
    r"((?:-?\d{1,4})\s*(?:K|°C|℃)?\s*(?:to|–|—|-|~)\s*(?:\d{2,4})\s*(?:(?:K|°C)\b|℃))"
)
MMC_COMPOSITE_RE = re.compile(r"\bmetal[-\s]+matrix\s+composites?\b", re.I)
MOHR_COULOMB_RE = re.compile(r"\bmohr[-\s]coulomb\b|\bbai[-\s]wierzbicki\b", re.I)


def extract_mechanics_card(work: RankedWork) -> Dict[str, object]:
    """Return structured Elicit-style parameter pills grounded in title/abstract."""
    text = f"{work.title or ''} {work.abstract or ''}"
    open_text = f"{text} {work.url or ''}"
    pills: List[Dict[str, str]] = []

    # 1. Material + Processing
    alloys = [label for label, pat in ALLOY_PATTERNS if pat.search(text)]
    procs = [label for label, pat in PROCESS_PATTERNS if pat.search(text)]
    if alloys or procs:
        head = alloys[0] if alloys else "金属材料"
        proc_str = f" · {'/'.join(procs[:2])}" if procs else ""
        pills.append({"kind": "material", "label": f"{head}{proc_str}"})

    # 2. Strain-rate & Temperature envelope
    rate_bits: List[str] = []
    m_rate = RATE_RANGE_RE.search(text)
    if m_rate:
        rate_bits.append(re.sub(r"\s+", " ", m_rate.group(1)).strip())
    elif re.search(r"\b(?:split\s+hopkinson|\bshpb\b|\bshtb\b|hopkinson\s+bar)\b|霍普金森", text, re.I):
        rate_bits.append("SHPB 高应变率")
    elif re.search(r"\bhigh\s+strain\s+rate\b|高应变率", text, re.I):
        rate_bits.append("高应变率")

    m_temp = TEMP_RANGE_RE.search(text)
    if m_temp:
        rate_bits.append(re.sub(r"\s+", " ", m_temp.group(1)).strip())
    elif re.search(r"\b(?:elevated\s+temperature|high\s+temperature|cryogenic|adiabatic\s+heating|taylor[-\s]quinney)\b|高温|低温|绝热升温", text, re.I):
        if re.search(r"taylor[-\s]quinney|adiabatic\s+(?:heating|shear)|绝热", text, re.I):
            rate_bits.append("热力耦合/绝热升温")
        else:
            rate_bits.append("温度效应")
    if rate_bits:
        pills.append({"kind": "condition", "label": " | ".join(rate_bits[:2])})

    # 3. Stress-state coverage
    has_triax = bool(re.search(r"\bstress\s+triaxiality\b|应力三轴度", text, re.I))
    has_lode = bool(re.search(r"\blode\s+(?:angle|parameter)\b|罗德(?:角|参数)", text, re.I))
    stress_bits: List[str] = []
    if has_triax and has_lode:
        stress_bits.append("三轴度 η + Lode θ̄")
    elif has_triax:
        stress_bits.append("应力三轴度 η")
    elif has_lode:
        stress_bits.append("Lode 参数")
    if re.search(r"\b(?:non[-\s]?proportional|strain\s+path\s+change)\b|非比例加载|路径变化", text, re.I):
        stress_bits.append("非比例路径")
    elif re.search(r"\b(?:biaxial|cruciform|in[-\s]plane\s+torsion|shear[-\s]compression|peirs)\b|双轴|压剪", text, re.I):
        stress_bits.append("多轴/压剪试样")
    if stress_bits:
        pills.append({"kind": "stress", "label": " · ".join(stress_bits[:2])})

    # 4. Constitutive/Fracture model + Calibration
    models = [
        label
        for label, pat in MODEL_PATTERNS
        if pat.search(text)
        and not (label == "MMC" and MMC_COMPOSITE_RE.search(text) and not MOHR_COULOMB_RE.search(text))
    ]
    calibs = [label for label, pat in CALIB_PATTERNS if pat.search(text)]
    if models or calibs:
        m_part = "/".join(models[:2])
        c_part = "+".join(calibs[:2])
        combined = f"{m_part} ({c_part})" if (m_part and c_part) else (m_part or f"标定: {c_part}")
        pills.append({"kind": "model", "label": combined})

    # 5. Solver / Subroutine / Validation
    solvers = [label for label, pat in SOLVER_PATTERNS if pat.search(text)]
    if solvers:
        pills.append({"kind": "solver", "label": " · ".join(solvers[:3])})

    # 6. Reproducibility / Open Artifacts badge
    open_badges = [label for label, pat in OPEN_CODE_PATTERNS if pat.search(open_text)]
    has_oa_pdf = bool(
        (work.extra or {}).get("oa_pdf_url")
        or re.search(r"arxiv\.org/", work.url or "", re.I)
    )
    if open_badges:
        pills.append({"kind": "open", "label": open_badges[0]})
    elif has_oa_pdf:
        pills.append({"kind": "oa", "label": "开放全文 PDF"})

    return {
        "pills": pills,
        "has_open_code_or_data": bool(open_badges),
    }


def attach_mechanics_cards(works: Iterable[RankedWork], enabled: bool = True) -> List[RankedWork]:
    items = list(works)
    if not enabled or not items:
        return items
    out: List[RankedWork] = []
    for work in items:
        card = extract_mechanics_card(work)
        if card["pills"]:
            extra = {
                **work.extra,
                "mechanics_pills": card["pills"],
                "has_open_artifacts": card["has_open_code_or_data"],
            }
            out.append(work.model_copy(update={"extra": extra}))
        else:
            out.append(work)
    return out


__all__ = ["extract_mechanics_card", "attach_mechanics_cards"]
