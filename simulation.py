def simulate(snapshot, scenario, severity):
    out = {k: dict(v) for k, v in snapshot.items()}
    f = float(severity)
    if scenario == "pandemic":
        out["patients"]["value"] += 80 * f
        out["beds"]["value"] += 55 * f
        out["icu"]["value"] += 12 * f
    elif scenario == "oxygen_shortage":
        out["icu"]["value"] += 8 * f
        if out["medicine_stock"].get("capacity"): out["medicine_stock"]["value"] -= 350 * f
    elif scenario == "equipment_failure":
        if out["icu"].get("capacity"): out["icu"]["capacity"] = max(1, out["icu"]["capacity"] - 6 * f)
    elif scenario == "mass_casualty":
        out["patients"]["value"] += 120 * f
        out["beds"]["value"] += 100 * f
        if out["staff_available"].get("capacity"): out["staff_available"]["value"] -= 20 * f
        if out["lab_queue"].get("capacity"): out["lab_queue"]["value"] += 60 * f
    elif scenario == "staff_absence":
        if out["staff_available"].get("capacity"): out["staff_available"]["value"] -= 35 * f

    risks = []
    for name, v in out.items():
        cap = v.get("capacity", 0)
        v["utilization"] = round((v["value"] / cap * 100) if cap else 0, 2)
        if cap and v["utilization"] > 100: risks.append(f"{name} exceeds capacity.")
        elif cap and v["utilization"] > 85: risks.append(f"{name} is in high-utilization range.")
    return {"scenario": scenario, "severity": severity, "projected_state": out, "risks": risks}
