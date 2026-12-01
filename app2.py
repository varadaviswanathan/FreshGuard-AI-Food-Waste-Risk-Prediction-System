
import difflib
import re
from html import escape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ==========================================================
# FILE NAMES  (change these to match your saved files)
# ==========================================================
BASE_DIR = Path(__file__).parent
FILES = {
    "model": "model.pkl",
    "product_encoder": "product_encoder.pkl",
    "day_encoder": "day_encoder.pkl",
    "risk_encoder": "risk_encoder.pkl",
}

st.set_page_config(page_title="FreshGuard", page_icon="🥗",
                   layout="wide", initial_sidebar_state="expanded")

# ==========================================================
# CONTENT  (each text is defined only once)
# ==========================================================
STORAGE_GUIDE = {
    "Milk": ("2-4°C", "Refrigerator"),
    "Bread": ("20-25°C", "Dry Shelf"),
    "Apple": ("4-8°C", "Cool Storage"),
    "Banana": ("13-15°C", "Room Temperature"),
    "Vegetables": ("5-10°C", "Vegetable Tray"),
    "Eggs": ("4-7°C", "Refrigerator"),
    "Fish": ("<0°C", "Freezer"),
    "Meat": ("<0°C", "Freezer"),
}

UNITS = ["Kg", "L", "Pieces"]
PRODUCT_UNITS = {"milk": "L", "juice": "L", "oil": "L", "eggs": "Pieces", "egg": "Pieces"}

RISK_INFO = {
    "Low": {
        "icon": "🟢", "color": "#2E9E5B", "bg": "#ECF9F1",
        "summary": "Product has a low chance of being wasted.",
        "discount": "0%",
        "actions": ["Continue regular monitoring",
                    "Follow the FIFO (First In, First Out) method"],
    },
    "Medium": {
        "icon": "🟡", "color": "#C98A00", "bg": "#FFF8E6",
        "summary": "Product needs closer attention.",
        "discount": "10%",
        "actions": ["Check this stock daily",
                    "Move it to the front shelf",
                    "Offer a promotional discount"],
    },
    "High": {
        "icon": "🔴", "color": "#D64545", "bg": "#FDEEEE",
        "summary": "High chance of food waste. Act immediately.",
        "discount": "25% - 40%",
        "actions": ["Prioritise this stock for immediate sale",
                    "Start a clearance sale",
                    "Reduce future orders if this happens often"],
    },
}

PAGES = (" Overview", " Risk Prediction")

# ==========================================================
# STYLE
# ==========================================================
st.markdown("""
<style>
.stApp {background:linear-gradient(180deg,#EEF8F3 0%,#F8FAFC 45%); color:#253243;}
#MainMenu, footer {visibility:hidden;}
header[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1050px; padding-top:3rem;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#FFFFFF,#EAF6F0);
    border-right:1px solid #D8E8E0;}
h1, h2, h3, h4 {color:#163D32 !important;}
[data-testid="stWidgetLabel"] p, [data-testid="stSidebar"] p {color:#314155;}
.banner {background:linear-gradient(120deg,#0F3D32,#1F7A5E 60%,#46A57C);
    padding:44px 40px; border-radius:22px; margin-bottom:24px;
    box-shadow:0 14px 30px rgba(15,61,50,.22);}
.banner .title {font-size:36px; font-weight:800; color:#FFFFFF;}
.banner .sub {font-size:16px; color:#E0F5EC; margin-top:6px;}
.objective {background:#FFFFFF; border-left:6px solid #1F7A5E;
    border-radius:16px; padding:28px 32px; font-size:19px; line-height:1.8;
    color:#314155; box-shadow:0 8px 22px rgba(20,60,45,.09);
    margin-bottom:24px;}
.features {display:grid; grid-template-columns:repeat(3,minmax(0,1fr));
    gap:20px; align-items:stretch;}
.features .card {margin:0;}
@media (max-width:768px) {.features {grid-template-columns:1fr;}}
.card {background:#FFFFFF; border-radius:16px; padding:22px; color:#314155;
    box-shadow:0 8px 22px rgba(20,60,45,.09); margin-bottom:12px;}
.card b {display:block; color:#1F2D3D; margin-bottom:8px;}
[data-testid="stVerticalBlockBorderWrapper"] {background:#FFFFFF;
    border-radius:18px;}
[data-testid="stMetric"] {background:#FFFFFF; border:1px solid #D8E8E0;
    border-radius:14px; padding:16px;}
[data-testid="stMetricLabel"] p, [data-testid="stMetricValue"] {color:#1F2D3D;}
div.stButton > button, div.stDownloadButton > button {width:100%;
    min-height:48px; border-radius:12px; font-weight:600; border:none;
    background:linear-gradient(120deg,#15604A,#238A69); color:#FFFFFF;
    box-shadow:0 6px 14px rgba(31,122,94,.25);}
div.stButton > button p, div.stDownloadButton > button p {color:#FFFFFF;}
div.stButton > button:hover, div.stDownloadButton > button:hover {
    filter:brightness(1.1); color:#FFFFFF;}
[data-testid="stSidebar"] div.stButton > button {min-height:50px;
    border-radius:12px; margin-bottom:4px;}
[data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
    background:#FFFFFF; border:1px solid #CBD5E1;}
[data-testid="stSidebar"] div.stButton > button[kind="secondary"] p {
    color:#253243;}
[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
    background:#E8F3EF; border-color:#1F6F5B;}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================
def banner(title, subtitle):
    st.markdown(f'<div class="banner"><div class="title">{title}</div>'
                f'<div class="sub">{subtitle}</div></div>',
                unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    return {name: joblib.load(BASE_DIR / file) for name, file in FILES.items()}


def clean(text):
    return re.sub(r"[^a-z]", "", str(text).lower())


def validate_product(name, products):
    """Return (matched_product, error_message)."""
    lookup = {clean(p): p for p in products}
    key = clean(name)
    if key in lookup:
        return lookup[key], None
    close = difflib.get_close_matches(key, list(lookup), n=1, cutoff=0.6)
    if close:
        return None, f"Product not found. Did you mean **{lookup[close[0]]}**?"
    return None, "Product not found. Available: " + ", ".join(map(str, products))


def is_weekend(day):
    # Must match the weekend rule used when training the model
    return str(day).strip().lower()[:3] in ("sat", "sun")


def apply_business_rules(risk, expiry_days, quantity, temperature):
    """Rules can raise the model's risk level, but never lower it."""
    levels = ["Low", "Medium", "High"]
    minimum = "Low"
    if expiry_days <= 2 or (expiry_days <= 5 and quantity >= 80):
        minimum = "High"
    elif expiry_days <= 7 or temperature >= 30:
        minimum = "Medium"
    return max(risk, minimum, key=levels.index)


def build_recommendations(risk, expiry_days, temperature, product):
    recs = list(RISK_INFO[risk]["actions"])
    if expiry_days == 0:
        # Expiring stock needs a safety check before any sale
        recs = ["Check the date label and condition now",
                "Remove any expired or unsafe stock from sale"]
    guide = STORAGE_GUIDE.get(str(product).title())
    if temperature >= 30 and not guide:
        recs.append("Move the product to suitable, cooler storage")
    return recs


# ==========================================================
# SIDEBAR
# ==========================================================
with st.sidebar:
    st.markdown("## 🥗 FreshGuard")
    st.session_state.setdefault("page", PAGES[0])
    for name in PAGES:
        st.button(
            name,
            key=f"nav_{name}",
            type="primary" if st.session_state["page"] == name else "secondary",
            on_click=st.session_state.update,
            kwargs={"page": name},
        )

page = st.session_state["page"]

# ==========================================================
# OVERVIEW PAGE
# ==========================================================
# if page == " Overview":
#     banner("🥗 FreshGuard", "AI-powered food waste risk management")
#     st.markdown(
#         '<div class="objective">To predict the food waste risk of products '
#         'before they expire, using machine learning, and to help retailers '
#         'reduce waste through timely actions and suitable discounts.</div>',
#         unsafe_allow_html=True)


if page == " Overview":
    banner("🥗 FreshGuard", "AI-Based Food Waste Risk Prediction System")

    st.markdown(
        """
        <div class="objective">
        <b>FreshGuard</b> is an AI-powered application that predicts the risk of food
        waste based on product details such as quantity, expiry days, storage
        temperature, and price. It helps retailers make better inventory decisions,
        reduce food waste, and improve profitability through timely actions and
        discount recommendations.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # One grid keeps all three cards aligned and equal in height
    st.markdown(
        '<div class="features">'
        '<div class="card"><b>🤖 Smart Prediction</b>Predict food waste risk using Machine Learning.</div>'
        '<div class="card"><b>📦 Inventory Support</b>Monitor stock and identify products needing attention.</div>'
        '<div class="card"><b>💰 Reduce Waste</b>'
        'Get discount and storage recommendations to minimize food waste.</div>'
        '</div>',
        unsafe_allow_html=True,
    )


# ==========================================================
# RISK PREDICTION PAGE
# ==========================================================
else:
    banner("Risk Prediction", "Enter the product details below")

    try:
        art = load_artifacts()
    except FileNotFoundError as error:
        st.error(f"Model file not found: {Path(error.filename).name}. Keep it in "
                 "the same folder as app.py, or edit FILES at the top of the code.")
        st.stop()

    products = list(art["product_encoder"].classes_)

    with st.container(border=True):
        col1, col2 = st.columns(2)
        with col1:
            product_name = st.text_input("Product Name", placeholder="Example: Milk")
            day = st.selectbox("Day of Week", list(art["day_encoder"].classes_))
            qty_col, unit_col = st.columns([2, 1])
            with qty_col:
                quantity = st.number_input("Quantity", min_value=1, value=20, step=1)
            with unit_col:
                default_unit = PRODUCT_UNITS.get(clean(product_name), "Kg")
                # The key changes with the default, so the unit follows the product
                unit = st.selectbox("Unit", UNITS,
                                    index=UNITS.index(default_unit),
                                    key=f"unit_{default_unit}")
        with col2:
            price = st.number_input("Price (₹)", min_value=1.0, value=50.0, step=1.0)
            expiry_days = st.number_input("Days to Expiry", min_value=0,
                                          value=5, step=1)
            temperature = st.number_input("Storage Temperature (°C)",
                                          value=20.0, step=1.0)

    inputs = (product_name, day, quantity, unit, price, expiry_days, temperature)

    if st.button("Predict Food Waste Risk"):
        st.session_state.pop("result", None)
        if not product_name.strip():
            st.warning("Please enter a product name.")
        else:
            product, message = validate_product(product_name, products)
            if product is None:
                st.error(message)
            else:
                sample = np.array([[
                    art["product_encoder"].transform([product])[0],
                    quantity,
                    price,
                    expiry_days,
                    temperature,
                    art["day_encoder"].transform([day])[0],
                    int(is_weekend(day)),
                ]])
                prediction = art["model"].predict(sample)
                label = art["risk_encoder"].inverse_transform(
                    prediction.astype(int))[0]
                risk = apply_business_rules(str(label).strip().title(),
                                            expiry_days, quantity, temperature)
                st.session_state["result"] = (inputs, product, risk)

    # Show the result only while it matches the current inputs.
    # It also stays visible after the report is downloaded.
    saved = st.session_state.get("result")
    if saved and saved[0] == inputs:
        _, product, risk = saved
        info = RISK_INFO[risk]
        discount = "Not applicable" if expiry_days == 0 else info["discount"]

        st.divider()
        st.markdown(
            f'<div class="card" style="background:{info["bg"]};min-height:0;'
            f'border-left:6px solid {info["color"]};">'
            f'<b style="font-size:24px;">{info["icon"]} {risk} Risk: '
            f'{escape(str(product))}</b>{info["summary"]}<br>'
            f'Stock: {quantity} {unit}</div>',
            unsafe_allow_html=True)

        left, right = st.columns([2, 1])
        with left:
            st.subheader("Recommended Actions")
            for rec in build_recommendations(risk, expiry_days,
                                             temperature, product):
                st.markdown(f"- {rec}")
        with right:
            st.metric("Suggested Discount", discount)

        guide = STORAGE_GUIDE.get(str(product).title())
        if guide:
            st.info(f"**Ideal storage:** {guide[1]} at {guide[0]}")

        report = pd.DataFrame([{
            "Product": product, "Quantity": quantity, "Unit": unit, "Price": price,
            "Expiry Days": expiry_days, "Temperature": temperature,
            "Day": day, "Risk": risk, "Discount": discount,
        }])
        st.download_button("Download Report (CSV)",
                           report.to_csv(index=False).encode("utf-8-sig"),
                           file_name="FreshGuard_Prediction_Report.csv",
                           mime="text/csv")

