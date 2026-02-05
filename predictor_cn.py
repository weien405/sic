import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from lime.lime_tabular import LimeTabularExplainer

st.set_page_config(page_title="SIC血小板 四分类组别预测（XGBoost）", layout="wide")

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "XGB.pkl"   # 训练脚本导出
XTEST_PATH = APP_DIR / "X_test.csv"

@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_x_test():
    return pd.read_csv(XTEST_PATH)

st.title("SIC血小板 四分类组别预测（XGBoost）")
st.caption("云端页面仅做推理：请先在本机运行 train_export_xgb_4class.py 生成 XGB.pkl 和 X_test.csv，再推送到 GitHub。")

# ---- 安全加载 ----
try:
    bundle = load_bundle()
except Exception as e:
    st.error("无法加载 XGB.pkl。请确认文件已提交到仓库根目录，并且 requirements.txt 包含 xgboost / imbalanced-learn 等依赖。")
    st.exception(e)
    st.stop()

try:
    X_test = load_x_test()
except Exception as e:
    st.warning("无法加载 X_test.csv（LIME 解释将不可用）。请确认 X_test.csv 在仓库根目录。")
    X_test = None

model = bundle["model"]
feature_cols = list(bundle["feature_cols"])
classes = [str(c) for c in bundle["classes"]]
n_classes = int(bundle.get("n_classes", len(classes)))
train_median = pd.Series(bundle.get("train_median", pd.Series(dtype=float)))

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """与训练阶段一致的基础预处理：数值化、缺失填充、类型转换。"""
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.apply(pd.to_numeric, errors="coerce")
    if not train_median.empty:
        df = df.fillna(train_median)
    df = df.fillna(0).astype(np.float32)
    return df

# -------- 输入界面（24项特征） --------
st.subheader("输入特征（24项）")
with st.form("input_form"):
    cols = st.columns(3)
    inputs = {}
    for i, feat in enumerate(feature_cols):
        with cols[i % 3]:
            dv = float(train_median.get(feat, 0.0)) if not train_median.empty else 0.0
            inputs[feat] = st.number_input(feat, value=dv, step=0.1, format="%.4f")
    submitted = st.form_submit_button("开始预测")

if submitted:
    x_row = pd.DataFrame([inputs], columns=feature_cols)
    x_row = preprocess(x_row)

    # 预测
    try:
        proba = model.predict_proba(x_row)[0]
        pred_idx = int(np.argmax(proba))
        pred_label = classes[pred_idx] if pred_idx < len(classes) else str(pred_idx)
    except Exception as e:
        st.error("预测失败：请确认模型与特征列顺序一致（24列），以及模型文件有效。")
        st.exception(e)
        st.stop()

    st.subheader("预测结果")
    c1, c2 = st.columns([1, 1])
    c1.metric("预测组别", pred_label)
    c2.metric("最高概率", f"{float(proba[pred_idx]):.4f}")

    df_prob = (
        pd.DataFrame({"组别": classes, "概率": [float(p) for p in proba]})
        .sort_values("概率", ascending=False)
        .reset_index(drop=True)
    )
    st.dataframe(df_prob, use_container_width=True)

    # -------- SHAP（单样本） --------
    st.subheader("SHAP 单样本解释（针对预测组别）")
    try:
        import shap  # 延迟导入，避免环境缺包导致页面无法加载

        # 从 pipeline 中取出 xgb（若存在）
        if hasattr(model, "named_steps") and "xgb" in model.named_steps:
            xgb = model.named_steps["xgb"]
        else:
            xgb = model

        explainer = shap.TreeExplainer(xgb)
        shap_exp = explainer(x_row)  # shap.Explanation

        vals = shap_exp.values if hasattr(shap_exp, "values") else shap_exp
        vals = np.asarray(vals)

        # 多分类常见形状：(1, n_features, n_classes)
        if vals.ndim == 3:
            contrib = vals[0, :, pred_idx]
        elif vals.ndim == 2:
            contrib = vals[0, :]
        else:
            contrib = vals.reshape(-1)

        feat_names = np.array(feature_cols)
        top_n = min(15, len(contrib))
        top_idx = np.argsort(np.abs(contrib))[-top_n:]

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(feat_names[top_idx], contrib[top_idx])
        ax.set_title(f"Top {top_n} 特征的 SHAP 贡献 | 预测={pred_label}")
        ax.set_xlabel("SHAP 值（对模型输出的影响）")
        plt.tight_layout()
        st.pyplot(fig)
    except Exception as e:
        st.warning("SHAP 生成失败（多为环境/版本差异导致）。")
        st.exception(e)

    # -------- LIME（多分类） --------
    st.subheader("LIME 单样本解释")
    if X_test is None:
        st.info("未提供 X_test.csv，LIME 暂不可用。")
    else:
        try:
            # 背景数据必须与 feature_cols 对齐
            X_bg = X_test[feature_cols].copy()
            X_bg = preprocess(X_bg)

            explainer = LimeTabularExplainer(
                training_data=X_bg.values,
                feature_names=feature_cols,
                class_names=classes,
                mode="classification"
            )

            def predict_fn(x_np):
                x_df = pd.DataFrame(x_np, columns=feature_cols)
                x_df = preprocess(x_df)
                return model.predict_proba(x_df)

            exp = explainer.explain_instance(
                data_row=x_row.values[0],
                predict_fn=predict_fn,
                num_features=min(15, len(feature_cols))
            )
            st.components.v1.html(exp.as_html(show_table=False), height=800, scrolling=True)
        except Exception as e:
            st.warning("LIME 生成失败。")
            st.exception(e)

# ---- 可选：展示训练阶段生成的图（如果你已把 results 目录推到 GitHub） ----
with st.expander("查看训练阶段生成的评估图 / SHAP 合并图（如已推送 results 目录）", expanded=False):
    results_dir = APP_DIR / "results_dev_4class_shap_bee_left_bar_right"
    if results_dir.exists():
        imgs = sorted(list(results_dir.glob("*.png")))
        if imgs:
            for p in imgs:
                st.image(str(p), caption=p.name, use_container_width=True)
        else:
            st.info("检测到 results 目录，但没有 png 文件。")
    else:
        st.info("未检测到 results_dev_4class_shap_bee_left_bar_right 目录。")
