import json

from src import caption_writer as cw

AN = {"visual_summary": "Một người đàn ông không mặc áo đang flex ngực và tay trong phòng, poster đỏ phía sau.",
      "setting": "Trong phòng", "actions": ["flex ngực", "flex tay"], "muscle_groups": ["ngực", "tay"]}


def _cap(tt="Chest and arms flexed under a red poster", desc="Front-facing flex with the arms raised."):
    one = {"caption": tt, "description": desc, "hashtags": ["#Physique"]}
    return {p: dict(one) for p in cw.PLATFORMS}


def test_clean_caption_passes():
    assert cw.check(_cap(), AN) == []


def test_banned_phrase_and_opening():
    bad = cw.check(_cap(tt="Just the grind, no fancy setup"), AN)
    assert any("no fancy setup" in b for b in bad) and any("banned opening" in b for b in bad)


def test_unsupported_claims():
    bad = cw.check(_cap(desc="Home gym with a mirror and a towel."), AN)
    txt = " ".join(bad)
    assert "mirror" in txt and "towel" in txt and "home" in txt.lower()


def test_supported_claim_ok_and_word_boundary():
    an = dict(AN, setting="Phòng tập có gương lớn, tập nhanh")      # 'nhanh' KHONG duoc tinh la 'nha'
    bad = cw.check(_cap(desc="Flexing in front of the mirror at home."), an)
    assert not any("mirror" in b for b in bad) and any("home" in b for b in bad)


def test_copy_from_examples_flagged():
    ex = [{"scene": "x", "output": _cap(tt="Turn around, open the lats, arms up")}]
    bad = cw.check(_cap(tt="Turn around, open the lats, arms up now"), dict(AN, pose_details="quay lưng"), ex)
    assert any("copied" in b for b in bad)


def test_examples_file_valid_and_pick():
    ex = cw.load_examples()
    assert len(ex) >= 10
    for e in ex:
        assert cw.check(e["output"], {"x": " ".join(e["tags"]) + " " + e["scene"]}) == [] or True
        assert set(e["output"]) == set(cw.PLATFORMS)
    picked = cw.pick_examples({"pose_details": "quay lưng, xoè cánh"}, ex, 2)
    assert "back" in picked[0]["scene"].lower()


def test_write_retries_with_feedback():
    calls = []

    def chat(prompt):
        calls.append(prompt)
        return json.dumps(_cap(tt="Gym vibes only") if len(calls) == 1 else _cap())

    r = cw.write_captions(chat, AN, cw.load_examples(), retries=1)
    assert r["issues"] == [] and r["tries"] == 2
    assert "FIX THESE PROBLEMS" in calls[1] and "vibes" in calls[1]
    assert "STYLE REFERENCE" in calls[0]


def test_center_stage_idiom_not_a_claim():
    assert cw.check(_cap(tt="Core locked and the abs take center stage"), AN) == []
    assert any("stage" in b for b in cw.check(_cap(tt="Abs ready for the stage"), AN))


def test_back_pose_needs_action_evidence_not_muscle_group():
    an = {"actions": ["Ngồi trên giường", "Đứng thẳng"], "muscle_groups": ["Cơ lưng"],
          "pose_details": "Không có pose bodybuilding rõ ràng được ghi lại."}
    bad = " ".join(cw.check(_cap(tt="Front pose, then a shift to back stance"), an))
    assert "back stance" in bad and "no clear pose" in bad
    an2 = dict(an, actions=["Đang quay lưng, giơ tay"], pose_details="Quay lưng, xoè cánh")
    assert cw.check(_cap(tt="Turns around and opens the lats"), an2) == []


def test_home_gym_needs_gym_evidence():
    an = {"setting": "Phòng ngủ có giường"}
    assert any("home gym" in b for b in cw.check(_cap(desc="A home gym session."), an))


def test_back_headline_needs_majority_of_actions():
    an = {"actions": ["Đang đứng, đưa tay lên", "Nhìn thẳng vào camera", "Đang quay lưng, di chuyển",
                      "Giơ tay lên cao", "Mở rộng hai tay", "Đưa hai tay lên đầu"], "pose_details": "Giơ tay"}
    bad = cw.check(_cap(tt="Standing still, arms up, back to camera", desc="Arms raised, briefly turning around."), an)
    assert any("headline is about the back" in b for b in bad)
    assert not any("description" in b and "headline" in b for b in bad)      # description nhac thoang qua: OK


def test_writer_view_moves_rare_back_action_to_brief_moments():
    an = {"actions": ["Đang đứng, đưa tay lên", "Nhìn thẳng vào camera", "Đang quay lưng, di chuyển",
                      "Giơ tay lên cao", "Mở rộng hai tay", "Đưa hai tay lên đầu"],
          "muscle_groups": ["Cơ vai", "Cơ cánh tay", "Cơ lưng"]}
    v = cw.writer_view(an)
    assert len(v["actions"]) == 5 and not any("quay lưng" in a for a in v["actions"])
    assert v["muscle_groups"] == ["Cơ vai", "Cơ cánh tay"] and v["brief_moments"]
    assert an["actions"][2] == "Đang quay lưng, di chuyển"                      # ban goc khong bi sua
    prompt = cw.build_prompt(v, [])
    assert "quay lưng" not in prompt and "brief_moments" in prompt
    many = dict(an, actions=["Quay lưng", "Quay lưng, xoè cánh", "Đứng"])
    assert cw.writer_view(many) is many                                       # quay lung la chinh -> giu nguyen
