import math
from typing import Dict, List, Sequence, Tuple

from nighttutor.curriculum_store.contracts import NightCourseCatalogItem
from nighttutor.class_recall.contracts import NightCourseRecallHit
from nighttutor.feedback_decay.contracts import NightCourseResolvedSignal
from nighttutor.coldstart_reranker.contracts import NightCourseRankedEntry

# 冷启保护的两个判定常量：样本足够线（含迟到补齐后的读数）与退选止损线。
NGT_COLDSTART_MIN_SAMPLES = 2
NGT_STOPLOSS_DROPOFF = 0.30
NGT_COLDSTART_BOOST = 0.35


def ngt_stable_softmax(ngt_logits: Sequence[float], ngt_temp: float = 1.0) -> List[float]:
    if not ngt_logits:
        return []
    ngt_t = max(1e-6, float(ngt_temp))
    ngt_sc = [float(x) / ngt_t for x in ngt_logits]
    ngt_pk = max(ngt_sc)
    ngt_ex = [math.exp(x - ngt_pk) for x in ngt_sc]
    ngt_dn = sum(ngt_ex)
    if ngt_dn <= 0.0:
        return [1.0 / len(ngt_logits) for _ in ngt_logits]
    return [v / ngt_dn for v in ngt_ex]


def ngt_hamilton_quota(ngt_weights: Dict[str, float], ngt_slots: int) -> Dict[str, int]:
    if ngt_slots <= 0 or not ngt_weights:
        return {}
    ngt_tw = sum(max(0.0, v) for v in ngt_weights.values())
    if ngt_tw <= 0.0:
        ngt_ks = sorted(ngt_weights)
        ngt_base = ngt_slots // len(ngt_ks)
        ngt_rem = ngt_slots % len(ngt_ks)
        return {k: ngt_base + (1 if i < ngt_rem else 0) for i, k in enumerate(ngt_ks)}
    ngt_ex = {k: (max(0.0, v) / ngt_tw) * ngt_slots for k, v in ngt_weights.items()}
    ngt_fl = {k: int(math.floor(v)) for k, v in ngt_ex.items()}
    ngt_left = ngt_slots - sum(ngt_fl.values())
    ngt_rems = sorted(ngt_ex.keys(), key=lambda k: (-(ngt_ex[k] - ngt_fl[k]), k))
    for ngt_rk in ngt_rems[:ngt_left]:
        ngt_fl[ngt_rk] += 1
    return ngt_fl


def ngt_is_coldstart_protected(class_item: NightCourseCatalogItem, ngt_sig: NightCourseResolvedSignal) -> bool:
    """新开课是否仍享有冷启保底。

    只有小样本（迟到退选记录尚未补齐）的新班始终可争取保底，不能因退选率高就出局；
    样本足够且退选已超过止损线的新班削减冷启保底。
    """
    if not class_item.course_is_new:
        return False
    if ngt_sig.ngt_sample_n < NGT_COLDSTART_MIN_SAMPLES:
        return True
    return ngt_sig.ngt_canon_val <= NGT_STOPLOSS_DROPOFF


def ngt_select_entries(
    ngt_hits: Sequence[NightCourseRecallHit],
    ngt_imap: Dict[str, NightCourseCatalogItem],
    ngt_smap: Dict[str, NightCourseResolvedSignal],
    ngt_limit: int,
    ngt_temp: float = 1.25,
    ngt_ood_th: float = 0.015,
) -> Tuple[List[NightCourseRankedEntry], Dict[str, int]]:
    ngt_sc: List[Tuple[float, NightCourseCatalogItem, NightCourseRecallHit, NightCourseResolvedSignal, bool, bool]] = []
    for ngt_hit in ngt_hits:
        class_item = ngt_imap[ngt_hit.course_id]
        ngt_sig = ngt_smap[ngt_hit.course_id]
        ngt_cold = ngt_is_coldstart_protected(class_item, ngt_sig)
        ngt_rel = not ngt_hit.ngt_low_rel
        ngt_lg = (ngt_hit.ngt_rrf * 32.0) + (class_item.ngt_base_score * 1.4)
        ngt_lg -= ngt_sig.ngt_canon_val * ngt_sig.ngt_decay * 1.8
        if ngt_cold:
            ngt_lg += NGT_COLDSTART_BOOST
        ngt_sc.append((ngt_lg, class_item, ngt_hit, ngt_sig, ngt_cold, ngt_rel))

    # 只沾通用词的低相关课不参与概率归一化，也不参与任何配额竞争。
    ngt_rel_sc = [r for r in ngt_sc if r[5]]
    ngt_low_sc = [r for r in ngt_sc if not r[5]]

    ngt_probs_rel = ngt_stable_softmax([r[0] for r in ngt_rel_sc], ngt_temp=ngt_temp)
    ngt_prob_map: Dict[int, float] = {}
    for ngt_idx, (_, class_item, _, _, _, _) in enumerate(ngt_rel_sc):
        ngt_prob_map[id(class_item)] = ngt_probs_rel[ngt_idx]

    ngt_zw: Dict[str, float] = {}
    for ngt_idx, (_, class_item, _, _, ngt_cold, _) in enumerate(ngt_rel_sc):
        ngt_bk = "ngt_new_explore" if ngt_cold else class_item.skill_track
        ngt_zw[ngt_bk] = ngt_zw.get(ngt_bk, 0.0) + max(0.1, ngt_probs_rel[ngt_idx])
    ngt_tn = min(ngt_limit, len(ngt_rel_sc))
    ngt_qts = ngt_hamilton_quota(ngt_zw, ngt_tn)

    ngt_cands = sorted(
        [
            (ngt_prob_map[id(r[1])], r[0], r[1], r[2], r[3], r[4], r[5])
            for r in ngt_rel_sc
        ],
        key=lambda r: (-r[0], r[2].course_id),
    )
    ngt_chosen: List[NightCourseRankedEntry] = []
    ngt_used_c: Dict[str, int] = {}
    ngt_used_id = set()

    def ngt_bucket(class_item: NightCourseCatalogItem, ngt_cold: bool) -> str:
        return "ngt_new_explore" if ngt_cold else class_item.skill_track

    def ngt_dec_reason(class_item: NightCourseCatalogItem, ngt_cold: bool, ngt_via_quota: bool, ngt_last_override: bool = False) -> str:
        if ngt_last_override:
            return "NGT_LAST_SLOT_STABLE"
        if class_item.course_is_new and not ngt_cold:
            return "NGT_COLDSTART_WITHHELD_STOPLOSS"
        if not ngt_via_quota:
            return "NGT_OVERFLOW_RANKED"
        return "NGT_COLDSTART_QUOTA" if ngt_cold else "NGT_DIVERSITY_QUOTA"

    def ngt_make_entry(ngt_pr, ngt_lg, class_item, ngt_hit, ngt_sig, ngt_cold, ngt_reason) -> NightCourseRankedEntry:
        return NightCourseRankedEntry(
            course_id=class_item.course_id,
            course_title=class_item.course_title,
            skill_track=class_item.skill_track,
            ngt_score=ngt_lg,
            ngt_prob=ngt_pr,
            ngt_sig_val=ngt_sig.ngt_canon_val,
            ngt_sig_src=ngt_sig.ngt_src_kind,
            ngt_fb_reason=ngt_sig.ngt_fb_reason,
            ngt_dec_reason=ngt_reason,
            ngt_ood=(ngt_hit.ngt_rrf < ngt_ood_th),
            ngt_sample_n=ngt_sig.ngt_sample_n,
            ngt_cold_protected=ngt_cold,
        )

    while len(ngt_chosen) < ngt_tn:
        ngt_left = ngt_tn - len(ngt_chosen)
        ngt_all_left = [c for c in ngt_cands if c[2].course_id not in ngt_used_id]
        if not ngt_all_left:
            break
        # 探索位只剩一个时，把这一格留给退选表现更稳的实训课：
        # 新班再多露一次虽有助判断退选是否偶然，但会挤掉表现更稳的实训课。
        ngt_last_slot = ngt_left == 1
        if ngt_last_slot:
            ngt_stable = [c for c in ngt_all_left if not c[2].course_is_new]
            ngt_pool = sorted(ngt_stable or ngt_all_left, key=lambda r: (-r[0], r[2].course_id))
            ngt_via_quota = any(
                ngt_used_c.get(ngt_bucket(c[2], c[5]), 0) < ngt_qts.get(ngt_bucket(c[2], c[5]), 1)
                for c in ngt_pool[:1]
            )
        else:
            ngt_pool = [
                c
                for c in ngt_all_left
                if ngt_used_c.get(ngt_bucket(c[2], c[5]), 0) < ngt_qts.get(ngt_bucket(c[2], c[5]), 1)
            ]
            ngt_via_quota = bool(ngt_pool)
            if not ngt_pool:
                ngt_pool = ngt_all_left
        ngt_pick = ngt_pool[0]
        ngt_pr, ngt_lg, class_item, ngt_hit, ngt_sig, ngt_cold, _ = ngt_pick
        ngt_bk = ngt_bucket(class_item, ngt_cold)
        ngt_used_c[ngt_bk] = ngt_used_c.get(ngt_bk, 0) + 1
        ngt_used_id.add(class_item.course_id)
        ngt_chosen.append(
            ngt_make_entry(
                ngt_pr,
                ngt_lg,
                class_item,
                ngt_hit,
                ngt_sig,
                ngt_cold,
                ngt_dec_reason(
                    class_item,
                    ngt_cold,
                    ngt_via_quota,
                    ngt_last_slot and not class_item.course_is_new,
                ),
            )
        )

    # 低相关课仅在不占配额的空余展示位补位，推荐概率保持为 0，不改变正常课概率。
    for ngt_lg, class_item, ngt_hit, ngt_sig, ngt_cold, _ in sorted(
        ngt_low_sc, key=lambda r: (r[1].course_id,)
    ):
        if len(ngt_chosen) >= ngt_limit:
            break
        if class_item.course_id in ngt_used_id:
            continue
        ngt_used_id.add(class_item.course_id)
        ngt_chosen.append(
            ngt_make_entry(0.0, ngt_lg, class_item, ngt_hit, ngt_sig, ngt_cold, "NGT_GENERIC_TERM_ONLY")
        )
    return ngt_chosen, ngt_qts
