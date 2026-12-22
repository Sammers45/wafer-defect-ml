"""Engineer-facing tool: classify a wafer, watch lot fail rate, check model health."""

import io
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from wafer import anomaly, data, drift, models
from wafer import config as C
from wafer.evaluate import load_checkpoint

BLUE, RED, GREY = "#257de0", "#dc3c3d", "#8a8a8a"
DIE_COLORS = np.array([[255, 255, 255], [207, 216, 220], [220, 60, 61]], np.uint8)

st.set_page_config(page_title="Wafer defect tool", layout="wide")


def metrics_file(name):
    path = C.METRICS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_resource
def champion():
    path = C.CHAMPION_DIR / "model.pt"
    if not path.exists():
        return None, None
    return load_checkpoint(path), json.loads((C.CHAMPION_DIR / "meta.json").read_text())


@st.cache_data
def test_wafers():
    pred, lab = C.PROCESSED / "test_predictions.parquet", C.PROCESSED / data.LABELED_META
    if not (pred.exists() and lab.exists()):
        return None
    p = pd.read_parquet(pred)
    cols = ["lot", "wafer_index", "offset", "h", "w", "label"]
    out = pd.read_parquet(lab, columns=cols).iloc[p["row"]].reset_index(drop=True)
    out["predicted"] = [C.CLASSES[i] for i in p["pred"]]
    return out


@st.cache_data
def lot_history():
    path = C.PROCESSED / "lots.parquet"
    return pd.read_parquet(path) if path.exists() else None


def read_upload(file):
    """Accepts a .npy array or a .csv of die values. Pickled arrays are refused."""
    if file.name.lower().endswith(".npy"):
        m = np.load(io.BytesIO(file.getvalue()), allow_pickle=False)
    else:
        m = pd.read_csv(file, header=None).to_numpy()
    if m.ndim != 2 or not np.isin(m, [0, 1, 2]).all():
        raise ValueError("The map must be a 2-D grid containing only 0, 1 and 2.")
    if not m.any():
        raise ValueError("The map has no dies.")
    if max(m.shape) > 512:
        raise ValueError("Each side of the map must be 512 dies or fewer.")
    return m.astype(np.uint8)


def enlarge(rgb, target=420):
    k = max(1, target // max(rgb.shape[:2]))
    return rgb.repeat(k, 0).repeat(k, 1)


def cam_overlay(m, cam):
    base = data.resize_nearest(m, cam.shape[0])
    grey = np.array([255, 205, 95], np.float32)[base][..., None].repeat(3, 2)
    hot = np.stack([np.full_like(cam, 37), np.full_like(cam, 125), np.full_like(cam, 224)], 2)
    a = 0.75 * cam[..., None]
    return (grey * (1 - a) + hot * a).astype(np.uint8)


def page_classify():
    st.title("Classify a wafer")
    model, meta = champion()
    if model is None:
        st.error("No champion model found. Run `make evaluate` first.")
        return
    tests, m, truth = test_wafers(), None, None
    sources = ["Upload a map"] if tests is None else ["Pick a test wafer", "Upload a map"]
    source = st.radio("Source", sources, horizontal=True)
    if source == "Pick a test wafer":
        a, b, c = st.columns(3)
        label = a.selectbox("Labelled pattern", C.CLASSES)
        only_wrong = b.checkbox("Only wafers the model got wrong")
        pool = tests[tests["label"] == label]
        if only_wrong:
            pool = pool[pool["predicted"] != label]
        if pool.empty:
            st.info("No test wafer matches.")
            return
        pick = c.selectbox(
            "Wafer",
            pool.index[:500],
            format_func=lambda i: f"{pool.at[i, 'lot']}, wafer {pool.at[i, 'wafer_index']}",
        )
        m, truth = data.get_map(data.open_maps(data.LABELED_BIN), pool.loc[pick]), label
    else:
        file = st.file_uploader(
            "CSV or .npy grid of die values: 0 off the wafer, 1 pass, 2 fail", ["csv", "npy"]
        )
        if file is None:
            return
        try:
            m = read_upload(file)
        except (ValueError, pd.errors.ParserError) as e:
            st.error(f"Could not read this map. {e}")
            return

    import torch

    x = models.to_input(m, model.input_size)
    with torch.inference_mode():
        p = model(x).softmax(1)[0].numpy()
    k, dies = int(p.argmax()), int((m > 0).sum())
    cols = st.columns(4)
    cols[0].metric("Predicted pattern", C.CLASSES[k])
    cols[1].metric("Probability", f"{p[k]:.1%}")
    cols[2].metric("Labelled pattern", truth or "not labelled")
    cols[3].metric("Fail rate", f"{(m == 2).sum() / dies:.1%}", help=f"{dies:,} dies")
    if dies < C.TINY_DIES:
        st.warning(f"Only {dies} dies. The model was trained on maps with {C.TINY_DIES} or more.")

    left, mid, right = st.columns(3)
    left.subheader("Wafer map")
    left.image(enlarge(DIE_COLORS[data.resize_nearest(m, C.LARGE_SIZE)]), width="stretch")
    left.caption("Red dies failed, grey dies passed.")
    mid.subheader("What the model looked at")
    cam = models.grad_cam(model, x)
    mid.image(enlarge(cam_overlay(m, cam)), width="stretch")
    mid.caption(f"Grad-CAM for {C.CLASSES[k]}. Stronger blue had more influence.")
    right.subheader("Probabilities")
    probs = pd.DataFrame({"Pattern": C.CLASSES, "Probability": p})
    right.altair_chart(
        alt.Chart(probs)
        .mark_bar(color=BLUE, cornerRadiusEnd=4, height=16)
        .encode(
            x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            y=alt.Y("Pattern:N", sort="-x", title=None),
            tooltip=["Pattern", alt.Tooltip("Probability:Q", format=".2%")],
        )
        .properties(height=320),
        width="stretch",
    )
    st.caption(f"Model version {meta['version']}, MLflow run {meta['run_id']}")


def page_yield():
    st.title("Yield monitor")
    lots, s = lot_history(), metrics_file("excursions.json")
    if lots is None or s is None:
        st.error("No lot history found. Run `make monitor` first.")
        return
    st.caption(
        "The dataset has no timestamps. Lots are shown in lot-index order, which stands in "
        "for production order."
    )
    c = st.columns(4)
    c[0].metric("Lots", f"{s['lots']:,}")
    c[1].metric("Flagged by EWMA", f"{s['lots_flagged_ewma']:,}")
    c[2].metric("Flagged by Isolation Forest", f"{s['lots_flagged_forest']:,}")
    c[3].metric("Flagged by both", f"{s['lots_flagged_both']:,}")

    last = int(lots["lot_index"].max())
    a, b = st.columns([3, 1])
    lo, hi = a.slider("Lot index range", 1, last, (1, last))
    method = b.selectbox("Mark lots flagged by", ["EWMA", "Isolation Forest"])
    flag = {"EWMA": "ewma_flag", "Isolation Forest": "forest_flag"}[method]
    view = lots[lots["lot_index"].between(lo, hi)].copy()
    if view.empty:
        st.info("No lots in this range.")
        return
    step = int(np.ceil(len(view) / 4000))
    thin = view.iloc[::step]
    x = alt.X("lot_index:Q", title="Lot index", scale=alt.Scale(domain=[lo, hi], nice=False))
    tip = [
        alt.Tooltip("lot:N", title="Lot"),
        alt.Tooltip("wafers:Q", title="Wafers"),
        alt.Tooltip("fail_rate:Q", title="Lot fail rate", format=".1%"),
        alt.Tooltip("ewma:Q", title="EWMA", format=".1%"),
        alt.Tooltip("ucl:Q", title="Upper limit", format=".1%"),
    ]
    y = alt.Y("ewma:Q", title="Fail rate", axis=alt.Axis(format="%"))
    names = ["EWMA of lot fail rate", "Control limits", "Flagged lot"]
    color = alt.Color(
        "k:N",
        title=None,
        scale=alt.Scale(domain=names, range=[BLUE, GREY, RED]),
        legend=alt.Legend(orient="top"),
    )
    base = alt.Chart(thin).encode(x=x)
    flagged = view[view[flag]].head(4000)
    chart = (
        base.mark_line(strokeWidth=1.5)
        .transform_calculate(k=f"'{names[0]}'")
        .encode(y=y, color=color, tooltip=tip)
        + base.mark_line(strokeDash=[5, 3])
        .transform_calculate(k=f"'{names[1]}'")
        .encode(y="ucl:Q", color=color)
        + base.mark_line(strokeDash=[5, 3])
        .transform_calculate(k=f"'{names[1]}'")
        .encode(y="lcl:Q", color=color)
        + alt.Chart(flagged)
        .mark_circle(size=60, opacity=0.9)
        .transform_calculate(k=f"'{names[2]}'")
        .encode(x=x, y="ewma:Q", color=color, tooltip=tip)
    )
    st.altair_chart(chart.properties(height=380), width="stretch")
    if step > 1:
        st.caption(f"The line shows every {step}th lot in this range. Every flagged lot is drawn.")
    st.subheader(f"Flagged lots in range: {int(view[flag].sum()):,}")
    cols = ["lot", "wafers", "fail_rate", "ewma", "ucl", "ewma_flag", "forest_flag"]
    st.dataframe(
        view.loc[view[flag], cols].sort_values("fail_rate", ascending=False),
        hide_index=True,
        width="stretch",
        column_config={
            "lot": "Lot",
            "wafers": "Wafers",
            "fail_rate": st.column_config.NumberColumn("Lot fail rate", format="percent"),
            "ewma": st.column_config.NumberColumn("EWMA", format="percent"),
            "ucl": st.column_config.NumberColumn("Upper limit", format="percent"),
            "ewma_flag": "EWMA flag",
            "forest_flag": "Isolation Forest flag",
        },
    )
    st.caption(
        f"EWMA uses lambda {anomaly.LAMBDA} and {anomaly.WIDTH:.0f}-sigma limits. "
        f"MLflow run {s['run_id']}."
    )


def page_health():
    st.title("Model health")
    t, d = metrics_file("test.json"), metrics_file("drift.json")
    if t is None:
        st.error("No test results found. Run `make evaluate` first.")
        return
    m = t["models"][t["champion_family"]]
    lo, hi = m["macro_f1_ci"]
    c = st.columns(4)
    c[0].metric("Test macro-F1", f"{m['macro_f1']:.3f}")
    c[1].metric("95% interval", f"{lo:.2f} to {hi:.2f}")
    c[2].metric("Rare-class recall", f"{m['rare_recall']:.3f}")
    c[3].metric("Test wafers", f"{t['test_wafers']:,}")
    rec = pd.DataFrame(
        {
            "Class": C.CLASSES,
            "Recall": [m["recall"][k] for k in C.CLASSES],
            "Low": [m["recall_ci"][k][0] for k in C.CLASSES],
            "High": [m["recall_ci"][k][1] for k in C.CLASSES],
            "Precision": [m["precision"][k] for k in C.CLASSES],
            "Test wafers": [t["support"][k] for k in C.CLASSES],
        }
    )
    left, right = st.columns(2)
    left.subheader("Recall per class, with 95% intervals")
    y = alt.Y("Class:N", sort=C.CLASSES, title=None)
    tip = ["Class", *(alt.Tooltip(f"{k}:Q", format=".3f") for k in ("Recall", "Low", "High"))]
    tip += ["Test wafers"]
    left.altair_chart(
        (
            alt.Chart(rec)
            .mark_rule(color=BLUE, strokeWidth=2)
            .encode(
                x=alt.X("Low:Q", title="Recall", scale=alt.Scale(domain=[0, 1])),
                x2="High:Q",
                y=y,
                tooltip=tip,
            )
            + alt.Chart(rec)
            .mark_circle(color=BLUE, size=90, opacity=1)
            .encode(x="Recall:Q", y=y, tooltip=tip)
        ).properties(height=380),
        width="stretch",
    )
    right.subheader("Confusion matrix")
    cm = np.array(m["confusion"])
    long = pd.DataFrame(
        [
            {
                "Labelled": a,
                "Predicted": b,
                "Wafers": int(cm[i, j]),
                "Share": cm[i, j] / cm[i].sum(),
            }
            for i, a in enumerate(C.CLASSES)
            for j, b in enumerate(C.CLASSES)
        ]
    )
    cell = alt.Chart(long).encode(
        x=alt.X("Predicted:N", sort=C.CLASSES, axis=alt.Axis(labelAngle=-45, labelOverlap=False)),
        y=alt.Y("Labelled:N", sort=C.CLASSES),
        tooltip=["Labelled", "Predicted", "Wafers", alt.Tooltip("Share:Q", format=".1%")],
    )
    right.altair_chart(
        (
            cell.mark_rect().encode(
                color=alt.Color(
                    "Share:Q", scale=alt.Scale(range=["#f4f8fd", "#0f4a96"]), legend=None
                )
            )
            + cell.transform_filter("datum.Wafers > 0")
            .mark_text(fontSize=11)
            .encode(
                text="Wafers:Q",
                color=alt.condition("datum.Share > 0.5", alt.value("white"), alt.value("#191919")),
            )
        ).properties(height=420),
        width="stretch",
    )
    with st.expander("Per-class table"):
        st.dataframe(rec.round(3), hide_index=True, width="stretch")
    st.caption(f"MLflow test run {m['test_run_id']}, training run {m['train_run_id']}")

    st.subheader("Latest drift report")
    if d is None:
        st.info("No drift report yet. Run `make drift`.")
        return
    if d["retrain"]:
        st.error("Drift is over the retraining threshold.", icon=":material/warning:")
    else:
        st.success("No signal is over the retraining threshold.", icon=":material/check:")
    names = {
        "fail_rate_psi": "Wafer fail rate",
        "wafer_size_psi": "Wafer size (dies per wafer)",
        "predicted_class_psi": "Predicted class mix",
    }
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Signal": v,
                    "PSI": round(d["scores"][k], 3),
                    "Without drift, 99% of the time below": round(
                        d["no_drift_99th_percentile"][k], 3
                    ),
                    "Threshold": d["threshold_psi"],
                    "Over threshold": k in d["signals_over_threshold"],
                }
                for k, v in names.items()
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"Reference: first {d['reference_lots']:,} lots. New production: last "
        f"{d['new_lots']:,} lots. Threshold is PSI {drift.PSI_THRESHOLD}. MLflow run {d['run_id']}."
    )


st.navigation(
    [
        st.Page(page_classify, title="Classify a wafer", icon=":material/search:", default=True),
        st.Page(page_yield, title="Yield monitor", url_path="yield", icon=":material/show_chart:"),
        st.Page(
            page_health, title="Model health", url_path="health", icon=":material/monitor_heart:"
        ),
    ]
).run()
