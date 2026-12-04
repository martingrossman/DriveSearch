"""Run semantic search queries against the indexed cam2.parquet."""
from drivesearch.store import Store
from drivesearch.encoder import Encoder
from drivesearch.search import search

def main():
    store = Store()
    encoder = Encoder("cuda")

    test_queries = [
        "car on the road",
        "driving at night on a dark highway",
        "headlights and street lights",
        "car driving past",
        "empty road at night",
        "foggy night driving",
        "road with streetlights",
    ]

    print("DriveSearch Semantic Search Results for 20250910_050847_split-008_cam2.parquet:")
    print("=" * 75)

    for q in test_queries:
        res = search(store, encoder, q)
        enc_ms = res["encode_ms"]
        srch_ms = res["search_ms"]
        hits = res["results"]
        print(f"\nQUERY: '{q}' ({len(hits)} segments, encode: {enc_ms:.1f}ms, search: {srch_ms:.1f}ms)")
        print("-" * 75)
        if not hits:
            print("  No qualifying matches above cutoff threshold.")
            continue

        for idx, hit in enumerate(hits, 1):
            s, e, t = hit["start"], hit["end"], hit["time"]
            sc = hit["score"]
            filename = hit["filename"]
            print(f"  [{idx}] {filename} | {s:4.1f}s - {e:4.1f}s (peak @ {t:4.1f}s) | Score: {sc:.4f}")
            if hit.get("boxes"):
                box_descs = [f"{b['label']} (conf: {b['confidence']:.2f})" for b in hit["boxes"]]
                print(f"      Detections at peak: {', '.join(box_descs)}")
            print(f"      Thumbnail: {hit['thumbnail']}")

if __name__ == "__main__":
    main()
