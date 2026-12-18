import json
import xml.etree.ElementTree as ET
import folium
from folium.plugins import SideBySideLayers
from openai import OpenAI
from pypdf import PdfReader
import requests
import streamlit as st
from streamlit_folium import st_folium
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

st.set_page_config(
    page_title="Spain & Mallorca Property Auditor", layout="wide"
)
st.title("🏡 Interactive Property & Historical Aerial Auditor")

IGN_LATEST = "https://www.ign.es/wms-inspire/pnoa-ma"
IGN_HIST = "https://www.ign.es/wms/pnoa-historico"
CAT_WMS = "https://ovc.catastro.meh.es/Cartografia/WMS/ServidorWMS.aspx"
CAT_WFS = "https://ovc.catastro.meh.es/INSPIRE/wfsCP.aspx"
IDEIB_PTM = "https://ideib.caib.es/geoserveis/services/public/GOIB_PTM_IB/MapServer/WMSServer"
CARTOCIUDAD_URL = "https://www.cartociudad.es/geocoder/api/geocoder/findJsonp"

PNOA_YEARS = {
    "Latest Official (2023/2024)": (IGN_LATEST, "OI.OrthoimageCoverage"),
    "2022": (IGN_HIST, "PNOA2022"),
    "2021": (IGN_HIST, "PNOA2021"),
    "2018 (LUIB Cutoff Year)": (IGN_HIST, "PNOA2018"),
    "2015 (Pre-2018 Proof)": (IGN_HIST, "PNOA2015"),
    "2012": (IGN_HIST, "PNOA2012"),
    "2010": (IGN_HIST, "PNOA2010"),
    "2008": (IGN_HIST, "PNOA2008"),
    "2006": (IGN_HIST, "PNOA2006"),
}

AI_PROVIDERS = {
    "Google Gemini (Free Key at aistudio.google.com)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "models": [
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash",
            "gemini-3-flash-preview",
            "gemini-2.5-flash",
        ],
    },
    "Groq (Free Key at console.groq.com)": {
        "base_url": "https://api.groq.com/openai/v1",
        "models": ["llama-3.3-70b-versatile"],
    },
    "OpenAI (Paid Key at platform.openai.com)": {
        "base_url": "https://api.openai.com/v1",
        "models": ["gpt-4o-mini"],
    },
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}


@st.cache_data(ttl=3600)
def get_catastro_data(ref_cat: str):
    rc14 = ref_cat.strip().upper()[:14]
    if len(rc14) < 14:
        return None

    wfs_params = {
        "service": "wfs",
        "version": "2.0.0",
        "request": "GetFeature",
        "STOREDQUERIE_ID": "GetParcel",
        "refcat": rc14,
        "srsname": "EPSG:4326",
    }
    try:
        resp = requests.get(
            CAT_WFS, params=wfs_params, headers=HEADERS, timeout=12, verify=False
        )
        if resp.status_code == 200 and b"posList" in resp.content:
            root = ET.fromstring(resp.content)
            pos_lists = root.findall(".//{*}posList")
            polygons = []
            all_lats, all_lons = [], []
            for pl in pos_lists:
                nums = [float(x) for x in pl.text.strip().split()]
                ring = [
                    [nums[i], nums[i + 1]] for i in range(0, len(nums) - 1, 2)
                ]
                if ring:
                    polygons.append(ring)
                    all_lats.extend(pt[0] for pt in ring)
                    all_lons.extend(pt[1] for pt in ring)
            if all_lats and all_lons:
                return {
                    "lat": sum(all_lats) / len(all_lats),
                    "lon": sum(all_lons) / len(all_lons),
                    "polygons": polygons,
                    "bounds": [
                        [min(all_lats), min(all_lons)],
                        [max(all_lats), max(all_lons)],
                    ],
                    "address": f"Parcela Catastral {rc14}",
                    "rc14": rc14,
                }
    except Exception:
        pass

    try:
        resp = requests.get(
            CARTOCIUDAD_URL,
            params={"q": rc14},
            headers=HEADERS,
            timeout=10,
            verify=False,
        )
        txt = resp.text
        if "(" in txt and ")" in txt:
            data = json.loads(txt[txt.find("(") + 1 : txt.rfind(")")])
            if "lat" in data and "lng" in data:
                return {
                    "lat": float(data["lat"]),
                    "lon": float(data["lng"]),
                    "polygons": [],
                    "bounds": None,
                    "address": data.get("address") or data.get("muni") or rc14,
                    "rc14": rc14,
                }
    except Exception:
        pass

    return None


def extract_pdf_text(uploaded_file):
    reader = PdfReader(uploaded_file)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def get_available_gemini_models(api_key: str):
    try:
        resp = requests.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            headers={"x-goog-api-key": api_key.strip()},
            timeout=10,
        )
        if resp.status_code == 200:
            models = resp.json().get("models", [])
            valid = [
                m["name"].replace("models/", "")
                for m in models
                if "generateContent" in m.get("supportedGenerationMethods", [])
                and "flash" in m["name"].lower()
            ]
            if valid:
                return valid
    except Exception:
        pass
    return []


def call_gemini_native(api_key: str, prompt: str, fallback_models: list):
    discovered = get_available_gemini_models(api_key)
    candidates = list(dict.fromkeys(fallback_models + discovered))
    last_err = None
    for model_name in candidates:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        resp = requests.post(
            url,
            headers={
                "x-goog-api-key": api_key.strip(),
                "Content-Type": "application/json",
            },
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=60,
        )
        if resp.status_code == 200:
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"]
        last_err = f"{model_name} -> HTTP {resp.status_code}: {resp.text[:300]}"
    raise RuntimeError(last_err)


with st.sidebar:
    st.header("1. Property Lookup")
    ref_input = st.text_input(
        "Referencia Catastral (14 or 20 chars)", value="07036A004000930000MP"
    )
    use_manual_gps = st.checkbox("Manual GPS Override", value=False)
    manual_lat = st.number_input("Latitude", value=39.615560, format="%.6f")
    manual_lon = st.number_input("Longitude", value=2.751450, format="%.6f")

    st.header("2. Compare Historical Years")
    year_left = st.selectbox(
        "Left Side (Before)", list(PNOA_YEARS.keys()), index=4
    )
    year_right = st.selectbox(
        "Right Side (After)", list(PNOA_YEARS.keys()), index=0
    )

    st.header("3. Official Overlays")
    show_catastro = st.checkbox("All Catastro Parcel Boundaries", value=True)
    show_ptm = st.checkbox(
        "Mallorca PTM Zoning (SRG / ANEI / ARIP)", value=False
    )
    ptm_opacity = st.slider("Zoning Opacity", 0.1, 1.0, 0.45)

    st.header("4. Buildability Calculator (SRG)")
    plot_area = st.number_input("Plot Surface (m²)", value=20651.0, step=100.0)
    built_area = st.number_input("Built Area (m²)", value=374.94, step=5.0)
    porch_area = st.number_input("Porches (m²)", value=83.76, step=5.0)
    max_pct = st.selectbox("Allowed Buildability %", [3.0, 2.0, 1.5], index=0)

    st.header("5. AI Audit & PDF Upload")
    pdf_file = st.file_uploader("Upload Nota Simple PDF", type=["pdf"])
    provider_name = st.selectbox(
        "Free / Paid AI Provider", list(AI_PROVIDERS.keys())
    )
    api_key = st.text_input(
        "API Key (Optional - or use Free Prompt Generator below)",
        type="password",
        placeholder="Paste Gemini, Groq, or OpenAI key...",
    )

if use_manual_gps:
    prop = {
        "lat": manual_lat,
        "lon": manual_lon,
        "polygons": [],
        "bounds": None,
        "address": f"Manual GPS ({ref_input})",
        "rc14": ref_input.strip()[:14],
    }
else:
    prop = get_catastro_data(ref_input)

if prop:
    st.success(
        f"**Property:** {prop['address']} | **Center GPS:** `{prop['lat']:.6f}, {prop['lon']:.6f}`"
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
                url=IDEIB_PTM,
                layers="0",
                name="PTM Mallorca Zoning",
                fmt="image/png",
                transparent=True,
                opacity=ptm_opacity,
            ).add_to(m)

        if show_catastro:
            folium.WmsTileLayer(
                url=CAT_WMS,
                layers="Catastro",
                name="Catastro Parcelas",
                fmt="image/png",
                transparent=True,
                opacity=0.75,
            ).add_to(m)

        if prop.get("polygons"):
            for ring in prop["polygons"]:
                folium.Polygon(
                    locations=ring,
                    color="#00FFFF",
                    weight=3,
                    fill=True,
                    fill_color="#00FFFF",
                    fill_opacity=0.12,
                    tooltip=f"Searched Parcel: {prop['rc14']}",
                ).add_to(m)
            if prop.get("bounds"):
                m.fit_bounds(prop["bounds"])
        else:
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

    st.divider()
    st.subheader("🤖 AI Legal & Urban Planning Audit")
    user_notes = st.text_area(
        "Optional context (e.g., 'Porch enclosed with sliding glass doors in 2023, pre-2015 roof')",
        height=70,
    )

    nota_text = extract_pdf_text(pdf_file) if pdf_file else ""
    audit_prompt = (
        "Act as a Spanish real estate and urban planning analyst specializing in Mallorca and Spain.\n"
        "Analyze this property:\n"
        f"- Referencia Catastral: {ref_input}\n"
        f"- Location: {prop['address']}\n"
        f"- Comparison Years Viewed: {year_left} vs {year_right}\n"
        f"- Plot Surface: {plot_area} m2 | Built Area: {built_area} m2 | Porches: {porch_area} m2 | Max Allowed ({max_pct}%): {max_m2:.2f} m2\n"
        f"- Owner Notes: {user_notes}\n\n"
        f"Nota Simple Text:\n{nota_text[:12000] if nota_text else '[No PDF uploaded]'}\n\n"
        "Provide a clear, structured audit covering:\n"
        "1. Registered square meters breakdown (living space, porches, terraces, pool, plot size).\n"
        "2. Liens, mortgages, or legal notices (Cargas) found in the Nota Simple.\n"
        "3. Urban planning risks (LUIB / pre-2018 vs post-2018 rules) and legalization options.\n"
        "4. Expected bank appraisal (tasacion) treatment.\n"
        "5. Actionable checklist for an architect or real estate lawyer."
    )

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        run_ai = st.button(
            "🔍 Run AI Audit (Using Free/Paid API Key)", type="primary"
        )
    with btn_col2:
        gen_prompt = st.button(
            "📋 Generate Prompt for Free Web Chat (No Key Needed)"
        )

    if gen_prompt:
        st.info(
            "Click the Copy icon in the top-right corner of the box below and paste it into free ChatGPT, Gemini, or Claude:"
        )
        st.code(audit_prompt, language="markdown")

    if run_ai:
        if not api_key:
            st.warning(
                "Enter a free API key from Google AI Studio or Groq in Section 5—or click 'Generate Prompt for Free Web Chat' without needing any key!"
            )
        else:
            provider = AI_PROVIDERS[provider_name]
            with st.spinner("Running AI legal and urban planning audit..."):
                try:
                    if "Google Gemini" in provider_name:
                        result_text = call_gemini_native(
                            api_key, audit_prompt, provider["models"]
                        )
                    else:
                        client = OpenAI(
                            api_key=api_key.strip(),
                            base_url=provider["base_url"],
                        )
                        response = client.chat.completions.create(
                            model=provider["models"][0],
                            messages=[{"role": "user", "content": audit_prompt}],
                        )
                        result_text = response.choices[0].message.content
                    st.markdown(result_text)
                except Exception as e:
                    st.error(f"API error: {e}")
else:
    st.warning(
        "Could not fetch parcel automatically. Tick 'Manual GPS Override' in the left sidebar."
    )
