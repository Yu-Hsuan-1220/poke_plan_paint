"""The qualitative picks: the teammates' selection CSVs (id,status,variant,video,note; status y = picked,
m = maybe, n = no), written by the pick gallery, live next to the outputs on /project2.

    custom/<image>_<set>  our annotated pokes, caption model + caption, video custom/cap/<id>/k<k>/video.mp4
    planner/<clip id>     Pexels bench clip, caption model + Gemini caption, variant p1 / p4

Stdlib only, so the h3 env can import it too.
"""
import csv
import os

SEL_DIR = "/project2/YuHsuanLee/poke_to_video_out"
SEL_CSVS = [os.path.join(SEL_DIR, f"selected_{s}.csv") for s in "AB"]


def selected(csvs=SEL_CSVS, status=("y",)):
    """-> [{"kind": custom|pexels, "id", "k" (custom) / "n" (pexels pokes), "video" (relative to outputs/), "note"}]"""
    out = []
    for f in csvs:
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            if r["status"] not in status:
                continue
            kind, cid = r["id"].split("/", 1)
            if kind == "custom":
                out.append({"kind": "custom", "id": cid, "k": int(r["variant"].split("k")[-1]), "video": r["video"],
                            "note": r["note"]})
            else:
                out.append({"kind": "pexels", "id": cid, "n": int(r["variant"][1:]), "video": r["video"],
                            "note": r["note"]})
    return out


if __name__ == "__main__":
    s = selected()
    print(len(s), "picked:", sum(x["kind"] == "custom" for x in s), "custom,", sum(x["kind"] == "pexels" for x in s),
          "pexels")
    for x in s:
        print(x)
