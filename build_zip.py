import base64
import zipfile
from pathlib import Path
from PIL import Image

# 1. Load and save clean PNG logo so all text is sharp
logo_source = Path("image_54ef0e.jpg")
logo_png = Path("logo.png")

img = Image.open(logo_source)
img.save(logo_png, format="PNG", optimize=True)

with open(logo_png, "rb") as f:
    logo_b64 = base64.b64encode(f.read()).decode("utf-8")

# 2. Read original app code and apply updates
source_code = Path("app_2.S").read_text(encoding="utf-8")

old_subtitle = (
    "<p>Descriptive Analytics • Predictive Models (GNB, Decision Tree, "
    "Logistic Regression, Random Forest) • Comparison Matrix • Confusion "
    "Matrices • ROC & AUC</p>"
)
updated_code = source_code.replace(old_subtitle, "")

start_marker = 'ISLE_LOGO_B64 = "'
start_idx = updated_code.index(start_marker)
end_idx = updated_code.index('"\n', start_idx)
updated_code = (
    updated_code[:start_idx]
    + f'ISLE_LOGO_B64 = "{logo_b64}"'
    + updated_code[end_idx + 1 :]
)

old_img = (
    '<img src="data:image/png;base64,{ISLE_LOGO_B64}" width="115" '
    'style="border-radius: 8px; display: block;" '
    'alt="ISLE Integrated Survey on Labor and Employment Logo" />'
)
new_img = (
    '<img src="data:image/png;base64,{ISLE_LOGO_B64}" '
    'style="width: 240px; max-width: 100%; height: auto; border-radius: 8px; '
    'display: block; object-fit: contain;" '
    'alt="Integrated Survey on Labor and Employment Logo" />'
)
updated_code = updated_code.replace(old_img, new_img)

old_frame = """        .logo-frame {
            background-color: #FFFFFF;
            padding: 8px 10px;
            border-radius: 14px;
            border: 2px solid #8B5CF6;
            box-shadow: 0 6px 14px rgba(124, 58, 237, 0.16);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }"""

new_frame = """        .logo-frame {
            background-color: #FFFFFF;
            padding: 10px 14px;
            border-radius: 14px;
            border: 2px solid #8B5CF6;
            box-shadow: 0 6px 14px rgba(124, 58, 237, 0.16);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            max-width: 270px;
        }"""
updated_code = updated_code.replace(old_frame, new_frame)

Path("streamlit_app.py").write_text(updated_code, encoding="utf-8")

requirements_text = (
    "streamlit\n"
    "numpy\n"
    "pandas\n"
    "requests\n"
    "matplotlib\n"
    "seaborn\n"
    "scikit-learn\n"
)
Path("requirements.txt").write_text(requirements_text, encoding="utf-8")

# 3. Bundle everything into a single ZIP file
zip_name = "ISLE_Survey_Dashboard_Updated.zip"
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write("streamlit_app.py", arcname="streamlit_app.py")
    zf.write("requirements.txt", arcname="requirements.txt")
    zf.write("logo.png", arcname="logo.png")

print(f"Created {zip_name} successfully.")
