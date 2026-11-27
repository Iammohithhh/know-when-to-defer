"""Download the CAS (formerly Pistoia Alliance) Chemical Safety Library records shared with PubChem.

Source: PubChem PUG-View annotations under the heading "CSL Reaction Information"
(https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/annotations/heading/JSON?heading=CSL%20Reaction%20Information).
CAS describes the library as a free database of hazardous reaction experiences that is shared with
PubChem (https://www.cas.org/resources/chemical-safety-library). Writes experiments/data/cas_csl_records.json
with one flat record per CSL entry and the download date.
"""
from datetime import date
import json
from pathlib import Path
import time
import urllib.request

URL = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/annotations/heading/JSON"
       "?heading=CSL%20Reaction%20Information&page={page}")
OUT = Path(__file__).parent / "data/cas_csl_records.json"


def text(value):
    return " ".join(s.get("String", "") for s in value.get("StringWithMarkup", [])).strip()


def fetch(page):
    request = urllib.request.Request(URL.format(page=page), headers={"User-Agent": "research-script"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)["Annotations"]


def main():
    first = fetch(1)
    annotations = list(first["Annotation"])
    for page in range(2, first.get("TotalPages", 1) + 1):
        time.sleep(0.5)
        annotations += fetch(page)["Annotation"]
    records = {}
    for a in annotations:
        fields = {}
        for d in a.get("Data", []):
            fields.setdefault(d.get("Name"), text(d.get("Value", {})))
        cids = sorted({c for c in a.get("LinkedRecords", {}).get("CID", [])})
        records[a["SourceID"]] = {"csl_id": a["SourceID"], "title": a.get("Name"), "pubchem_cids": cids,
                                  "url": a.get("URL"), **fields}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"source": "PubChem PUG-View, heading 'CSL Reaction Information' "
                                         "(CAS Chemical Safety Library, formerly Pistoia Alliance)",
                               "downloaded": date.today().isoformat(),
                               "records": sorted(records.values(), key=lambda r: r["csl_id"])},
                              indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} with {len(records)} records")


if __name__ == "__main__":
    main()
