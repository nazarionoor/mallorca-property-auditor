import json
import urllib3
import xml.etree.ElementTree as ET
import folium
from folium.plugins import SideBySideLayers
from openai import OpenAI
from pypdf import PdfReader
import requests
import streamlit as st
from streamlit_folium import st_folium

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

st.set_page_config(
    page_title="Spain & Mallorca Property Auditor", layout="wide"
)
st.title("🏡 Interactive Property & Historical Aerial Auditor")

PNOA_YEARS = {
    "Latest Official (2023/2024)": (
        "https://ign.es",
        "OI.OrthoimageCoverage",
    ),
    "2022": ("https://ign.es", "PNOA2022"),
    "2021": ("https://ign.es", "PNOA2021"),
    "2018 (LUIB Cutoff Year)": (
        "https://ign.es",
        "PNOA2018",
    ),
    "2015 (Pre-2018 Proof)": (
        "https://ign.es",
        "PNOA2015",
    ),
    "2012": ("https://ign.es", "PNOA2012"),
    "2010": ("https://ign.es", "PNOA2010"),
    "2008": ("https://ign.es", "PNOA2008"),
    "2006": ("https://ign.es", "PNOA2006"),
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

@st.cache_data(ttl=3600)
def get_catastro_data(ref_cat: str):
    rc14 = ref_cat.strip().upper()[:14]
    if len(rc14) < 14:
        return None

    # 1. Primary: Official Spanish Catastro OVC Web Service
    ovc_urls = [
        "https://meh.es",
        "http://meh.es",
    ]
    params = {"Provincia": "", "Municipio": "", "SRS": "EPSG:4326", "RC": rc14}
    for url in ovc_urls:
        try:
            resp = requests.get(
                url, params=params, headers=HEADERS, timeout=10, verify=False
            )
            if resp.status_code == 200 and b"<xcen>" in resp.content:
                root = ET.fromstring(resp.content)
                ns = {"cat": "http://meh.es"}
                xcen = root.find(".//cat:xcen", ns)
                ycen = root.find(".//cat:ycen", ns)
                ldt = root.find(".//cat:ldt", ns)
                if xcen is not None and ycen is not None:
                    return {
                        "lat": float(ycen.text),
                        "lon": float(xcen.text),
                        "address": ldt.text if ldt is not None else rc14,
                        "rc14": rc14,
                    }
        except Exception:
            continue

    # 2. Fallback: Spanish IGN CartoCiudad Geocoder (JSON endpoint)
    try:
        cc_url = "https://www.cartociudad.es/geocoder/api/geocoder/find"
        resp = requests.get(
            cc_url,
            params={"q": rc14},
            headers=HEADERS,
            timeout=10,
            verify=False,
        )
        if resp.status_code == 200:
            data = resp.json()
            if "lat" in data and "lng" in data:
                return {
                    "lat": float(data["lat"]),
                    "lon": float(data["lng"]),
                    "address": data.get("address") or data.get("muni") or rc14,
                    "rc14": rc14,
                }
    except Exception:
        pass

    return None

def extract_pdf_text(uploaded_file):
    reader = PdfReader(uploaded_file)
    return "\n".join(page.extract_text() or "" for page in reader.pages)

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("1. Property Lookup")
    ref_input = st.text_input(
        "Referencia Catastral (14 or 20 chars)", value="07036A004000930000MP"
    )
    use_manual_gps = st.checkbox("Manual GPS Override (if Catastro is down)", value=False)
    manual_lat = st.number_input("Latitude", value=39.615200, format="%.6f")
    manual_lon = st.number_input("Longitude", value=2.750100, format="%.6f")

    st.header("2. Compare Historical Years")
    year_left = st.selectbox(
        "Left Side (Before)", list(PNOA_YEARS.keys()), index=4
    )
    year_right = st.selectbox(
        "Right Side (After)", list(PNOA_YEARS.keys()), index=0
    )

    st.header("3. Official Overlays")
    show_catastro = st.checkbox("Catastro Parcel Boundaries", value=True)
    show_ptm = st.checkbox(
        "Mallorca PTM Zoning (SRG / ANEI / ARIP)", value=False
    )
    ptm_opacity = st.slider("Zoning Opacity", 0.1, 1.0, 0.45)

    st.header("4. Buildability Calculator (SRG)")
    plot_area = st.number_input("Plot Surface (m²)", value=20651.0, step=100.0)
    built_area = st.number_input("Built Area (m²)", value=374.94, step=5.0)
    porch_area = st.number_input("Porches (m²)", value=83.76, step=5.0)
    max_pct = st.selectbox("Allowed Buildability %", [3.0, 2.0, 1.5], index=0)

    st.header("5. AI Legal Audit Settings")
    api_key = st.text_input(
        "OpenAI API Key (Optional)", type="password", placeholder="sk-..."
    )
    pdf_file = st.file_uploader("Upload Nota Simple PDF", type=["pdf"])

# --- MAIN DISPLAY ---
if use_manual_gps:
    prop = {
        "lat": manual_lat,
        "lon": manual_lon,
        "address": f"Manual GPS ({ref_input})",
        "rc14": ref_input.strip()[:14],
    }
else:
    prop = get_catastro_data(ref_input)

if prop:
    st.success(
        f"**Property:** {prop['address']} | **GPS:** `{prop['lat']:.6f}, {prop['lon']:.6f}`"
    )

    map_col, calc_col = st.columns([3, 1])

    with map_col:
        st.caption(
            f"Drag the vertical slider on the map to compare **{year_left}** (Left) vs. **{year_right}** (Right)"
        )
        m = folium.Map(
            location=[prop["lat"], prop["lon"]],
            zoom_start=18,
            max_zoom=21,
            tiles=None,
        )

        left_url, left_layer_name = PNOA_YEARS[year_left]
        layer_left = folium.WmsTileLayer(
            url=left_url,
            layers=left_layer_name,
            name=f"Before ({year_left})",
            fmt="image/jpeg",
            transparent=False,
        ).add_to(m)

        right_url, right_layer_name = PNOA_YEARS[year_right]
        layer_right = folium.WmsTileLayer(
            url=right_url,
            layers=right_layer_name,
            name=f"After ({year_right})",
            fmt="image/jpeg",
            transparent=False,
        ).add_to(m)

        SideBySideLayers(layer_left=layer_left, layer_right=layer_right).add_to(
            m
        )

        if show_ptm:
            folium.WmsTileLayer(
                url="https://caib.es",
                layers="0",
                name="PTM Mallorca Zoning",
                fmt="image/png",
                transparent=True,
                opacity=ptm_opacity,
            ).add_to(m)

        if show_catastro:
            folium.WmsTileLayer(
                url="https://ovc.catastro.meh.es/Cartografia/WMS/ServidorWMS.aspx",
                layers="Catastro",
                name="Catastro Parcelas",
                fmt="image/png",
                transparent=True,
                opacity=0.85,
            ).add_to(m)

        folium.Marker(
            [prop["lat"], prop["lon"]], tooltip=prop["rc14"]
        ).add_to(m)
        st_folium(m, width=950, height=600, returned_objects=[])

    with calc_col:
        st.subheader("📐 Buildability Check")
        max_m2 = plot_area * (max_pct / 100.0)
        total_enclosed = built_area + porch_area
        remaining = max_m2 - total_enclosed

        st.metric(f"Max Allowed ({max_pct}%)", f"{max_m2:,.2f} m²")
        st.metric("Total Built + Porches", f"{total_enclosed:,.2f} m²")
        st.metric(
            "Spare Capacity",
            f"{remaining:,.2f} m²",
            delta="Legal Capacity OK" if remaining >= 0 else "Over Limit",
        )

    # --- AI LEGAL AUDIT SECTION ---
    st.divider()
    st.subheader("🤖 AI Legal & Urban Planning Audit")
    user_notes = st.text_area(
        "Optional context (e.g., 'Porch enclosed with sliding glass doors in 2023, pre-2015 roof')",
        height=70,
    )

    if st.button("🔍 Run AI Legal Audit", type="primary"):
        if not api_key:
            st.warning(
                "Please enter your OpenAI API key in the sidebar (Section 5) to run the AI audit."
            )
        elif not pdf_file:
            st.warning(
                "Please upload a Nota Simple PDF in the sidebar (Section 5) first."
            )
        else:
            with st.spinner(
                "Analyzing Nota Simple and urban planning parameters..."
            ):
                nota_text = extract_pdf_text(pdf_file)
                client = OpenAI(api_key=api_key)
                prompt = f"""
                Act as a Spanish real estate and urban planning analyst specializing in Mallorca and Spain.
                Analyze this property:
                - Referencia Catastral: {ref_input}
                - Location: {prop['address']}
                - Comparison Years Viewed: {year_left} vs {year_right}
                - Owner Notes: {user_notes}

                Nota Simple Text:
                {nota_text[:12000]}

                Provide a clear, structured audit covering:
                1. Registered square meters breakdown (living space, porches, terraces, pool, plot size).
                2. Liens, mortgages, or legal notices (Cargas) found in the Nota Simple.
                3. Urban planning risks (LUIB / pre-2018 vs post-2018 rules) and legalization options.
                4. Expected bank appraisal (tasación) treatment.
                5. Actionable checklist for an architect or real estate lawyer.
                """
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
