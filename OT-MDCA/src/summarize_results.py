import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(BASE_DIR, "results")

def show_main(tag="vit_b16"):
    p = os.path.join(RES_DIR, f"main_results_{tag}.json")
    if not os.path.exists(p):
        print("Missing", p)
        return
    d = json.load(open(p, "r", encoding="utf-8"))
    print(f"================ {tag.upper()} SUMMARY ================")
    for k in ["cifar10_c_avg", "cifar100_c_avg", "cross_domain_avg"]:
        if k not in d:
            continue
        print(f"\n[{k}]")
        for m, v in d[k].items():
            print(f"  {m:16s}: Acc={v['acc']:6.2f} | F1={v['macro_f1']:6.2f} | ECE={v['ece']:5.2f} | KL={v['pred_kl_uniform']:.3f} | Time={v['time_sec']:.3f}s")
    print("\n[Cross-Domain Per Dataset (Acc / ECE)]")
    for ds, mdict in d.get("cross_domain", {}).items():
        row = " | ".join([f"{m[:5]}={v['acc']:5.2f}/{v['ece']:4.2f}" for m, v in mdict.items()])
        print(f"  {ds:12s}: {row}")
    print("\n[Clean CIFAR]")
    for ds, mdict in d.get("clean", {}).items():
        row = " | ".join([f"{m[:5]}={v['acc']:5.2f}/{v['ece']:4.2f}" for m, v in mdict.items()])
        print(f"  {ds:12s}: {row}")

if __name__ == "__main__":
    show_main("vit_b16")
    show_main("vit_b32")
