
import os
import json
from pathlib import Path
from datetime import date

import streamlit as st
import pandas as pd
import plotly.express as px

from dotenv import load_dotenv

from database import (
    initialize_database,
    get_all_bills,
    save_bill,
    delete_bill,
    delete_all_bills
)

from bill_reader import extract_bill

from ai_engine import (
    analyze_electricity_bill,
    ask_billwise_ai,
    API_KEY
)

from analytics import (
    prepare_dataframe,
    detect_unusual_usage,
    calculate_appliance_cost
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

st.set_page_config(
    page_title="BillWise AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# 2. CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0b1220, #111c32, #14243d);
    color: #f1f5f9;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: #f8fafc !important;
    font-weight: 750 !important;
}

.stApp p,
.stApp label,
.stApp li,
.stMarkdown {
    color: #e2e8f0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0a1425;
    border-right: 1px solid #263750;
}

section[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #172943, #1d3554);
    border: 1px solid #355477;
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: 0 5px 18px rgba(0,0,0,0.2);
}

div[data-testid="stMetricLabel"] p {
    color: #cbd5e1 !important;
    font-size: 14px !important;
    font-weight: 600 !important;
}

div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] > div {
    color: #ffffff !important;
    font-size: 30px !important;
    font-weight: 800 !important;
}

div[data-testid="stMetricDelta"] {
    color: #5eead4 !important;
}

/* Charts */
div[data-testid="stPlotlyChart"] {
    background: #172943;
    border: 1px solid #304966;
    border-radius: 16px;
    padding: 10px;
}

/* Inputs */
.stTextInput input,
.stNumberInput input,
.stDateInput input,
.stTextArea textarea {
    background: #172943 !important;
    color: #ffffff !important;
    border: 1px solid #496582 !important;
    border-radius: 9px !important;
}

/* Dropdowns */
div[data-baseweb="select"] > div {
    background: #172943 !important;
    color: #ffffff !important;
    border-color: #496582 !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #0ea5e9, #6366f1);
    color: #ffffff !important;
    border: none;
    border-radius: 10px;
    padding: 0.55rem 1.1rem;
    font-weight: 700;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(90deg, #0284c7, #4f46e5);
    color: white !important;
}

/* Tables */
div[data-testid="stDataFrame"],
div[data-testid="stTable"] {
    background: #172943;
    border: 1px solid #304966;
    border-radius: 12px;
}

/* Alerts and expanders */
div[data-testid="stAlert"] {
    border-radius: 12px;
}

details {
    background: #172943;
    border: 1px solid #304966;
    border-radius: 12px;
}

/* File uploader */
div[data-testid="stFileUploader"] {
    background: #172943;
    border: 1px dashed #4b7095;
    border-radius: 14px;
    padding: 12px;
}

/* Tabs */
button[data-baseweb="tab"] {
    color: #cbd5e1 !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #38bdf8 !important;
}

/* Footer */
.billwise-footer {
    text-align: center;
    color: #94a3b8;
    padding: 25px 0 10px 0;
    font-size: 13px;
}

/* Custom hero section */
.hero {
    background: linear-gradient(110deg, #12375a, #253b72);
    padding: 28px;
    border-radius: 18px;
    border: 1px solid #42628b;
    margin-bottom: 25px;
}

.hero h1 {
    margin-bottom: 5px;
}

.hero p {
    color: #dbeafe !important;
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. HELPER FUNCTIONS
# --------------------------------------------------

def safe_number(value, default=0.0):
    try:
        if value is None or str(value).strip() == "":
            return default
        return float(str(value).replace(",", "").replace("₹", "").strip())
    except (ValueError, TypeError):
        return default


def format_money(value):
    if value is None:
        return "₹0.00"
    return "₹{:,.2f}".format(safe_number(value))


def get_bill_dataframe(bills):
    if not bills:
        return pd.DataFrame()

    df = pd.DataFrame(bills)

    for column in ["units", "amount"]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    if "bill_date" in df.columns:
        df["period"] = pd.to_datetime(
            df["bill_date"], errors="coerce"
        )

    elif "period_end" in df.columns:
        df["period"] = pd.to_datetime(
            df["period_end"], errors="coerce"
        )

    else:
        df["period"] = pd.NaT

    return df


def make_chart_theme(fig, title):
    fig.update_layout(
        title=title,
        title_font_color="#ffffff",
        paper_bgcolor="#172943",
        plot_bgcolor="#172943",
        font=dict(color="#e2e8f0"),
        xaxis=dict(
            title_font_color="#cbd5e1",
            tickfont_color="#e2e8f0",
            gridcolor="#304966"
        ),
        yaxis=dict(
            title_font_color="#cbd5e1",
            tickfont_color="#e2e8f0",
            gridcolor="#304966"
        ),
        legend=dict(font=dict(color="#e2e8f0")),
        margin=dict(l=20, r=20, t=60, b=20)
    )
    return fig


def get_bill_text(bill):
    return json.dumps(bill, indent=2, default=str)


def show_groq_status():
    if API_KEY:
        st.success("Groq API key detected.")
    else:
        st.error(
            "Groq API key is missing. Add GROQ_API_KEY to your "
            ".env file in the same folder as app.py, then restart Streamlit."
        )


# --------------------------------------------------
# 4. DATABASE INITIALIZATION
# --------------------------------------------------

initialize_database()


# --------------------------------------------------
# 5. SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:
    st.markdown("# ⚡ BillWise AI")
    st.caption("Your intelligent electricity companion")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Upload Bill",
            "Bill Comparison",
            "Appliance Calculator",
            "AI Advisor",
            "Bill History",
            "About"
        ]
    )

    st.divider()

    st.markdown("### AI Connection")
    if API_KEY:
        st.success("Groq connected")
    else:
        st.error("API key missing")

    st.caption("Smart energy. Smarter savings.")


# Load saved bills
bills = get_all_bills()
df = get_bill_dataframe(bills)


# --------------------------------------------------
# 6. DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>⚡ Welcome to BillWise AI</h1>
        <p>Your personal electricity bill analysis and energy-saving dashboard.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Your Electricity Overview")

    total_bills = len(bills)

    total_units = (
        safe_number(df["units"].sum())
        if not df.empty and "units" in df.columns else 0
    )

    total_amount = (
        safe_number(df["amount"].sum())
        if not df.empty and "amount" in df.columns else 0
    )

    average_amount = (
        total_amount / total_bills if total_bills > 0 else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Bills", str(total_bills))
    col2.metric("Total Consumption", "{:,.0f} kWh".format(total_units))
    col3.metric("Total Bill Amount", format_money(total_amount))
    col4.metric("Average Bill", format_money(average_amount))

    st.divider()

    if not df.empty:

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            if "amount" in df.columns:
                amount_df = df.copy()
                amount_df = amount_df.dropna(subset=["amount"])

                if "period" in amount_df.columns:
                    amount_df = amount_df.sort_values("period")

                fig = px.bar(
                    amount_df,
                    x="period" if "period" in amount_df.columns else "id",
                    y="amount",
                    color_discrete_sequence=["#38bdf8"],
                    labels={
                        "period": "Bill Date",
                        "amount": "Amount (₹)"
                    }
                )

                make_chart_theme(fig, "Electricity Bill Amount")
                st.plotly_chart(fig, use_container_width=True)

        with chart_col2:
            if "units" in df.columns:
                units_df = df.copy()
                units_df = units_df.dropna(subset=["units"])

                if "period" in units_df.columns:
                    units_df = units_df.sort_values("period")

                fig = px.line(
                    units_df,
                    x="period" if "period" in units_df.columns else "id",
                    y="units",
                    markers=True,
                    color_discrete_sequence=["#2dd4bf"],
                    labels={
                        "period": "Bill Date",
                        "units": "Units Consumed (kWh)"
                    }
                )

                make_chart_theme(fig, "Electricity Consumption Trend")
                st.plotly_chart(fig, use_container_width=True)

        st.subheader("Consumption Insights")

        if len(df) >= 3 and "units" in df.columns:
            try:
                unusual = detect_unusual_usage(df)

                if unusual:
                    st.warning(
                        "Your latest electricity consumption may be unusually high. "
                        "Review your recent bills and appliance usage."
                    )
                else:
                    st.success(
                        "No unusual consumption increase was flagged "
                        "by the current screening."
                    )
            except Exception:
                st.info(
                    "More comparable bill records are needed for usage screening."
                )
        else:
            st.info(
                "Add at least 3 bills to enable unusual-consumption screening."
            )

        st.subheader("Recent Bills")

        display_columns = [
            col for col in [
                "id", "provider", "bill_date", "units", "amount", "due_date"
            ]
            if col in df.columns
        ]

        if display_columns:
            st.dataframe(
                df[display_columns].head(5),
                use_container_width=True,
                hide_index=True
            )

    else:
        st.info(
            "Your dashboard is ready! Upload your first electricity bill "
            "to see your consumption, spending and insights here."
        )

        st.markdown("### Get started")
        st.write("1. Open **Upload Bill** from the sidebar.")
        st.write("2. Upload your electricity bill.")
        st.write("3. Verify the extracted information.")
        st.write("4. Save it to build your personal electricity history.")

    st.markdown(
        '<div class="billwise-footer">BillWise AI • Understand your bill. '
        'Control your consumption. Save smarter.</div>',
        unsafe_allow_html=True
    )


# --------------------------------------------------
# 7. UPLOAD BILL
# --------------------------------------------------

elif page == "Upload Bill":

    st.title("📄 Upload Your Electricity Bill")
    st.write(
        "Upload a PDF or image. BillWise AI will extract the information "
        "for you to review before saving."
    )

    uploaded_file = st.file_uploader(
        "Choose your electricity bill",
        type=["pdf", "jpg", "jpeg", "png", "webp"]
    )

    if uploaded_file is not None:

        st.info("File selected: " + uploaded_file.name)

        if st.button("🔍 Extract Bill Information", use_container_width=True):

            with st.spinner("Reading your electricity bill..."):

                try:
                    extracted = extract_bill(uploaded_file)

                    if not isinstance(extracted, dict):
                        raise ValueError(
                            "The bill reader did not return structured data."
                        )

                    st.session_state["extracted_bill"] = extracted
                    st.session_state["uploaded_bill_name"] = uploaded_file.name

                    st.success("Bill information extracted. Please verify it below.")

                except Exception as e:
                    st.error("Could not extract the bill.")
                    st.exception(e)

    extracted = st.session_state.get("extracted_bill")

    if extracted:

        st.divider()
        st.subheader("Verify Extracted Information")

        st.warning(
            "AI extraction can make mistakes. Please check the values "
            "against your original electricity bill before saving."
        )

        with st.form("verify_bill_form"):

            provider = st.text_input(
                "Electricity Provider",
                value=str(extracted.get("provider") or "")
            )

            consumer_id = st.text_input(
                "Consumer ID",
                value=str(extracted.get("consumer_id") or "")
            )

            col1, col2 = st.columns(2)

            with col1:
                bill_date = st.text_input(
                    "Bill Date",
                    value=str(extracted.get("bill_date") or "")
                )

                period_start = st.text_input(
                    "Billing Period Start",
                    value=str(extracted.get("period_start") or "")
                )

                due_date = st.text_input(
                    "Due Date",
                    value=str(extracted.get("due_date") or "")
                )

            with col2:
                period_end = st.text_input(
                    "Billing Period End",
                    value=str(extracted.get("period_end") or "")
                )

                units = st.number_input(
                    "Units Consumed (kWh)",
                    min_value=0.0,
                    value=max(0.0, safe_number(extracted.get("units"))),
                    step=1.0
                )

                amount = st.number_input(
                    "Bill Amount (₹)",
                    min_value=0.0,
                    value=max(0.0, safe_number(extracted.get("amount"))),
                    step=100.0
                )

            tariff = st.text_input(
                "Tariff / Plan",
                value=str(extracted.get("tariff") or "")
            )

            notes = st.text_area(
                "Additional Notes",
                value=str(extracted.get("notes") or "")
            )

            submitted = st.form_submit_button(
                "💾 Verify and Save Bill",
                use_container_width=True
            )

            if submitted:

                bill_data = {
                    "provider": provider,
                    "consumer_id": consumer_id,
                    "bill_date": bill_date,
                    "period_start": period_start,
                    "period_end": period_end,
                    "due_date": due_date,
                    "units": units,
                    "amount": amount,
                    "tariff": tariff,
                    "notes": notes
                }

                try:
                    save_bill(bill_data)

                    st.success("Your verified bill has been saved!")

                    st.session_state.pop("extracted_bill", None)
                    st.session_state.pop("uploaded_bill_name", None)

                    st.rerun()

                except Exception as e:
                    st.error("Could not save the bill.")
                    st.exception(e)

        st.divider()

        st.subheader("AI Bill Explanation")

        show_groq_status()

        if API_KEY:

            question = st.text_area(
                "Ask AI to explain this bill",
                value="Explain my electricity bill, its main charges and ways I could save money."
            )

            if st.button("✨ Analyze My Bill"):

                with st.spinner("BillWise AI is analyzing your bill..."):

                    try:
                        bill_text = get_bill_text(extracted)

                        answer = analyze_electricity_bill(
                            bill_text,
                            question
                        )

                        st.markdown("### AI Analysis")
                        st.markdown(answer)

                    except Exception as e:
                        st.error("AI analysis failed.")
                        st.exception(e)


# --------------------------------------------------
# 8. BILL COMPARISON
# --------------------------------------------------

elif page == "Bill Comparison":

    st.title("📊 Compare Your Electricity Bills")
    st.write(
        "Compare two saved bills to understand changes in electricity "
        "consumption and spending."
    )

    if len(bills) < 2:

        st.info("Save at least two bills to use bill comparison.")

    else:

        bill_options = {}

        for bill in bills:
            label = (
                str(bill.get("provider") or "Unknown Provider")
                + " | "
                + str(bill.get("bill_date") or "Unknown Date")
                + " | ID "
                + str(bill.get("id"))
            )
            bill_options[label] = bill

        labels = list(bill_options.keys())

        col1, col2 = st.columns(2)

        with col1:
            old_label = st.selectbox(
                "Select Older / First Bill",
                labels,
                index=min(1, len(labels) - 1)
            )

        with col2:
            new_label = st.selectbox(
                "Select Newer / Second Bill",
                labels,
                index=0
            )

        old_bill = bill_options[old_label]
        new_bill = bill_options[new_label]

        if old_bill["id"] == new_bill["id"]:
            st.warning("Please select two different bills.")

        else:

            old_units = safe_number(old_bill.get("units"))
            new_units = safe_number(new_bill.get("units"))

            old_amount = safe_number(old_bill.get("amount"))
            new_amount = safe_number(new_bill.get("amount"))

            unit_change = (
                ((new_units - old_units) / old_units) * 100
                if old_units else None
            )

            amount_change = (
                ((new_amount - old_amount) / old_amount) * 100
                if old_amount else None
            )

            st.divider()
            st.subheader("Comparison Results")

            c1, c2 = st.columns(2)

            with c1:
                st.metric(
                    "Consumption Change",
                    "{:+.1f}%".format(unit_change)
                    if unit_change is not None else "N/A"
                )

            with c2:
                st.metric(
                    "Bill Amount Change",
                    "{:+.1f}%".format(amount_change)
                    if amount_change is not None else "N/A"
                )

            comparison_df = pd.DataFrame({
                "Metric": ["Units Consumed (kWh)", "Bill Amount (₹)"],
                "First Bill": [old_units, old_amount],
                "Second Bill": [new_units, new_amount]
            })

            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True
            )

            chart_data = pd.DataFrame({
                "Bill": ["First Bill", "Second Bill"],
                "Consumption (kWh)": [old_units, new_units],
                "Amount (₹)": [old_amount, new_amount]
            })

            fig = px.bar(
                chart_data,
                x="Bill",
                y=["Consumption (kWh)", "Amount (₹)"],
                barmode="group",
                color_discrete_sequence=["#38bdf8", "#a78bfa"]
            )

            make_chart_theme(fig, "Bill Comparison")
            st.plotly_chart(fig, use_container_width=True)

            if unit_change is not None:
                if unit_change > 0:
                    st.warning(
                        "Your consumption increased compared with the first bill."
                    )
                elif unit_change < 0:
                    st.success(
                        "Your consumption decreased compared with the first bill."
                    )
                else:
                    st.info("Your consumption remained the same.")


# --------------------------------------------------
# 9. APPLIANCE COST CALCULATOR
# --------------------------------------------------

elif page == "Appliance Calculator":

    st.title("🔌 Appliance Electricity Cost Calculator")

    st.write(
        "Estimate how much an appliance contributes to your electricity bill."
    )

    appliance_presets = {
        "Air Conditioner": 1500,
        "Refrigerator": 200,
        "Television": 100,
        "Washing Machine": 500,
        "Ceiling Fan": 75,
        "LED Bulb": 12,
        "Laptop": 65,
        "Water Heater": 2000,
        "Other": 100
    }

    col1, col2 = st.columns(2)

    with col1:
        appliance = st.selectbox(
            "Choose Appliance",
            list(appliance_presets.keys())
        )

        watts = st.number_input(
            "Power Rating (Watts)",
            min_value=1.0,
            value=float(appliance_presets[appliance]),
            step=10.0
        )

        hours = st.number_input(
            "Hours Used Per Day",
            min_value=0.0,
            max_value=24.0,
            value=5.0,
            step=0.5
        )

    with col2:
        days = st.number_input(
            "Days Used Per Month",
            min_value=1,
            max_value=31,
            value=30
        )

        rate = st.number_input(
            "Electricity Rate (₹ per unit)",
            min_value=0.0,
            value=8.0,
            step=0.5
        )

    if st.button("Calculate Appliance Cost", use_container_width=True):

        energy = (watts * hours * days) / 1000
        estimated_cost = energy * rate

        st.divider()
        st.subheader("Your Estimated Cost")

        c1, c2 = st.columns(2)

        c1.metric("Monthly Energy", "{:.2f} kWh".format(energy))
        c2.metric("Estimated Monthly Cost", format_money(estimated_cost))

        st.info(
            "This is an estimate using a flat electricity rate. "
            "Actual bills may include slabs, fixed charges, taxes and other fees."
        )

        chart_df = pd.DataFrame({
            "Category": ["Energy Used", "Estimated Cost"],
            "Value": [energy, estimated_cost]
        })

        fig = px.bar(
            chart_df,
            x="Category",
            y="Value",
            color="Category",
            color_discrete_sequence=["#38bdf8", "#a78bfa"]
        )

        make_chart_theme(fig, "Appliance Usage Estimate")
        st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# 10. AI ADVISOR
# --------------------------------------------------

elif page == "AI Advisor":

    st.title("🤖 BillWise AI Advisor")

    st.write(
        "Ask questions about your electricity bills, consumption patterns "
        "and possible ways to save money."
    )

    show_groq_status()

    if not API_KEY:

        st.warning(
            "Add your Groq API key to the .env file to activate the AI Advisor."
        )

    else:

        if not bills:
            st.info(
                "You can ask general electricity questions now. "
                "Save bills to get answers based on your personal history."
            )

        question = st.text_area(
            "Your question",
            placeholder="Example: Why has my electricity bill increased?"
        )

        if st.button("Ask BillWise AI", use_container_width=True):

            if not question.strip():
                st.warning("Please enter a question first.")

            else:

                with st.spinner("BillWise AI is thinking..."):

                    try:
                        history_context = json.dumps(
                            bills,
                            indent=2,
                            default=str
                        )

                        answer = ask_billwise_ai(
                            question,
                            history_context
                        )

                        st.markdown("### Answer")
                        st.markdown(answer)

                    except Exception as e:
                        st.error("The AI Advisor could not respond.")
                        st.exception(e)


# --------------------------------------------------
# 11. BILL HISTORY
# --------------------------------------------------

elif page == "Bill History":

    st.title("📚 Your Electricity Bill History")

    if not bills:

        st.info("No saved bills yet. Upload your first bill to begin.")

    else:

        history_df = pd.DataFrame(bills)

        st.metric("Total Saved Bills", len(history_df))

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            label="⬇ Download Bill History as CSV",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="billwise_bill_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.divider()

        st.subheader("Delete a Bill")

        if "id" in history_df.columns:

            bill_ids = history_df["id"].tolist()

            selected_id = st.selectbox(
                "Select Bill ID to Delete",
                bill_ids
            )

            if st.button("Delete Selected Bill"):

                try:
                    delete_bill(int(selected_id))
                    st.success("Bill deleted successfully.")
                    st.rerun()

                except Exception as e:
                    st.error("Could not delete the selected bill.")
                    st.exception(e)

        st.divider()

        st.subheader("Delete All History")

        confirm_delete = st.checkbox(
            "I understand that deleting all bills cannot be undone."
        )

        if st.button(
            "Delete All Bills",
            disabled=not confirm_delete
        ):

            try:
                delete_all_bills()
                st.success("All saved bills have been deleted.")
                st.rerun()

            except Exception as e:
                st.error("Could not delete bill history.")
                st.exception(e)


# --------------------------------------------------
# 12. ABOUT
# --------------------------------------------------

elif page == "About":

    st.title("ℹ️ About BillWise AI")

    st.markdown("""
    <div class="hero">
        <h1>⚡ BillWise AI</h1>
        <p>Understand your electricity bill. Discover patterns.
        Make smarter energy decisions.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("What does BillWise AI do?")

    features = [
        ("📄 Smart Bill Reader",
         "Extracts important information from electricity bills."),
        ("📊 Interactive Dashboard",
         "Visualizes electricity consumption and bill spending."),
        ("📈 Bill Comparison",
         "Compares saved bills and identifies changes."),
        ("🔌 Appliance Calculator",
         "Estimates the energy use and cost of appliances."),
        ("🤖 AI Advisor",
         "Answers electricity questions using saved bill history."),
        ("📚 Bill History",
         "Stores verified bills locally and supports CSV export.")
    ]

    for heading, description in features:
        with st.container(border=True):
            st.markdown("### " + heading)
            st.write(description)

    st.subheader("Technology Used")

    st.write("""
    - Python
    - Streamlit
    - Groq API
    - SQLite
    - Pandas
    - Plotly
    - PyMuPDF and PDF extraction tools
    """)

    st.subheader("Important Limitations")

    st.write("""
    - Always verify AI-extracted bill information.
    - Appliance costs are estimates, not official utility calculations.
    - Unusual usage screening is an indicator, not a fault diagnosis.
    - Bill history is stored locally on your computer.
    """)


# --------------------------------------------------
# 13. FOOTER
# --------------------------------------------------

st.markdown(
    '<div class="billwise-footer">'
    '⚡ BillWise AI | Smarter Electricity Management'
    '</div>',
    unsafe_allow_html=True
)
