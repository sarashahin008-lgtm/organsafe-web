import os
import io
import csv
import json
import math
import sqlite3
import datetime
import urllib.request
import urllib.parse
import numpy as np
from flask import Flask, render_template, request, jsonify, Response

try:
    from scipy.interpolate import interp1d
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

app = Flask(__name__)

SIGMA_SB = 5.670374419e-8
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "organsafe_history.db")


class ValidationError(Exception):
    """خطأ في التحقق من صحة المدخلات."""
    pass


@app.errorhandler(ValidationError)
def handle_validation_error(err):
    return jsonify({"error": str(err), "status": "validation_error"}), 400


# ==============================================================================
# 1. PROTOCOLS, MATERIALS, PCM PRESETS & SCENARIOS
# ==============================================================================

ORGAN_PROTOCOLS = {
    "Heart (القلب)": {
        "shape": "heart", "target_min": 4.0, "target_max": 8.0, "ideal_init": 4.0,
        "mass_kg": 2.2, "cp_j_kgk": 3800.0, "max_cit_hr": 6.0, "q10": 2.2,
        "solution_vol_l": 1.8, "metabolic_w": 0.12,
        "notes": "Hypothermic Preservation | Safe: 4.0°C – 8.0°C | Max CIT: ~6h"
    },
    "Kidney (الكلية)": {
        "shape": "kidney", "target_min": 2.0, "target_max": 6.0, "ideal_init": 4.0,
        "mass_kg": 1.8, "cp_j_kgk": 3850.0, "max_cit_hr": 30.0, "q10": 2.0,
        "solution_vol_l": 1.5, "metabolic_w": 0.08,
        "notes": "Static Cold Storage (UW/HTK) | Safe: 2.0°C – 6.0°C | Max CIT: ~30h"
    },
    "Liver (الكبد)": {
        "shape": "liver", "target_min": 2.0, "target_max": 8.0, "ideal_init": 4.0,
        "mass_kg": 3.2, "cp_j_kgk": 3820.0, "max_cit_hr": 12.0, "q10": 2.1,
        "solution_vol_l": 2.5, "metabolic_w": 0.16,
        "notes": "Static Cold Storage | Safe: 2.0°C – 8.0°C | Max CIT: ~12h"
    },
    "Cornea (القرنية)": {
        "shape": "cornea", "target_min": 2.0, "target_max": 8.0, "ideal_init": 4.0,
        "mass_kg": 0.6, "cp_j_kgk": 3950.0, "max_cit_hr": 168.0, "q10": 1.8,
        "solution_vol_l": 0.3, "metabolic_w": 0.02,
        "notes": "Optisol-GS Medium | Safe: 2.0°C – 8.0°C | Max CIT: ~7 Days"
    },
}

INSULATION_MATERIALS = {
    "Polyurethane Foam (PU)": {"k": 0.024, "density": 40.0, "cp": 1400.0, "cost_per_kg": 8.5, "co2_per_kg": 3.8},
    "Expanded Polystyrene (EPS)": {"k": 0.035, "density": 25.0, "cp": 1300.0, "cost_per_kg": 4.5, "co2_per_kg": 3.2},
    "Vacuum Insulated Panel (VIP)": {"k": 0.006, "density": 180.0, "cp": 850.0, "cost_per_kg": 42.0, "co2_per_kg": 6.5},
    "Silica Aerogel Blanket": {"k": 0.015, "density": 150.0, "cp": 1000.0, "cost_per_kg": 55.0, "co2_per_kg": 7.0},
}

PCM_PRESETS = {
    "Custom PCM": {"t_melt_c": 4.5, "latent_heat_kj_kg": 220.0, "specific_heat_kj_kgk": 2.1, "density_kg_m3": 880.0},
    "Paraffin RT4 (+4°C)": {"t_melt_c": 4.0, "latent_heat_kj_kg": 180.0, "specific_heat_kj_kgk": 2.0, "density_kg_m3": 880.0},
    "Paraffin RT5HC (+5°C)": {"t_melt_c": 5.0, "latent_heat_kj_kg": 250.0, "specific_heat_kj_kgk": 2.0, "density_kg_m3": 880.0},
    "Bio-Eutectic (+4.5°C)": {"t_melt_c": 4.5, "latent_heat_kj_kg": 235.0, "specific_heat_kj_kgk": 2.2, "density_kg_m3": 950.0},
    "Water/Ice Pack (0°C - Risk!)": {"t_melt_c": 0.0, "latent_heat_kj_kg": 334.0, "specific_heat_kj_kgk": 2.1, "density_kg_m3": 920.0},
}

SURFACE_COATINGS = {
    "White Reflective (أبيض عاكس)": {"absorptivity": 0.15, "emissivity": 0.88},
    "Standard Medical (طبي قياسي)": {"absorptivity": 0.35, "emissivity": 0.85},
    "Metallic Silver (فضي معدني)": {"absorptivity": 0.22, "emissivity": 0.40},
    "Dark Shell (داكن)": {"absorptivity": 0.80, "emissivity": 0.90},
}

TRANSPORT_MODES = {
    "stationary": {"label": "Stationary / Hospital", "h_in": 5.0, "h_out_mult": 1.0},
    "ambulance": {"label": "Ambulance (Vibration)", "h_in": 10.5, "h_out_mult": 1.25},
    "air_cargo": {"label": "Air Cargo (Altitude)", "h_in": 8.0, "h_out_mult": 0.85},
    "multimodal": {"label": "Multimodal Transit", "h_in": 9.0, "h_out_mult": 1.15},
}

TRANSPORT_SCENARIOS = {
    "Standard Trip (20→30→35→25°C)": [(0.0, 20.0), (2.0, 30.0), (4.0, 35.0), (6.0, 25.0)],
    "Desert Heatwave (28→38→44→34°C)": [(0.0, 28.0), (2.0, 38.0), (4.0, 44.0), (6.0, 34.0)],
    "Mild Air Transit (18→24→26→20°C)": [(0.0, 18.0), (2.0, 24.0), (4.0, 26.0), (6.0, 20.0)],
    "Cold Climate (8→14→16→10°C)": [(0.0, 8.0), (2.0, 14.0), (4.0, 16.0), (6.0, 10.0)],
}


# ==============================================================================
# 2. VALIDATION & DATABASE HELPERS
# ==============================================================================

def to_float(val, name, min_v=None, max_v=None, default=None):
    if val is None or val == "":
        if default is not None:
            return float(default)
        raise ValidationError(f"Missing numeric value for '{name}'.")
    try:
        num = float(val)
    except (TypeError, ValueError):
        raise ValidationError(f"Invalid numeric value for '{name}': {val}")
    if math.isnan(num) or math.isinf(num):
        raise ValidationError(f"Invalid non-finite value for '{name}'.")
    if min_v is not None and num < min_v:
        num = float(min_v)
    if max_v is not None and num > max_v:
        num = float(max_v)
    return num


def to_int(val, name, min_v=None, max_v=None, default=None):
    if val is None or val == "":
        if default is not None:
            return int(default)
        raise ValidationError(f"Missing integer value for '{name}'.")
    try:
        num = int(round(float(val)))
    except (TypeError, ValueError):
        raise ValidationError(f"Invalid integer value for '{name}': {val}")
    if min_v is not None and num < min_v:
        num = int(min_v)
    if max_v is not None and num > max_v:
        num = int(max_v)
    return num


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS simulation_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                organ TEXT NOT NULL,
                material TEXT NOT NULL,
                num_layers INTEGER NOT NULL,
                pcm_enabled INTEGER NOT NULL,
                safe_hold_hr REAL NOT NULL,
                final_temp_c REAL NOT NULL,
                viability_pct REAL NOT NULL,
                mass_kg REAL NOT NULL,
                cost_usd REAL NOT NULL,
                payload_json TEXT NOT NULL,
                summary_json TEXT NOT NULL
            )
        """)
        conn.commit()


def save_run_to_db(payload, result):
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute("""
            INSERT INTO simulation_runs (
                created_at, organ, material, num_layers, pcm_enabled,
                safe_hold_hr, final_temp_c, viability_pct, mass_kg, cost_usd,
                payload_json, summary_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            result["organ"],
            result["container"]["material"],
            result["container"]["num_layers"],
            1 if result["pcm"]["enabled"] else 0,
            result["sim"]["safe_hold_hr"],
            result["sim"]["final_temp_c"],
            result["sim"]["viability_pct"],
            result["container"]["mass_kg"],
            result["container"]["cost_usd"],
            json.dumps(payload),
            json.dumps({
                "organ": result["organ"],
                "container": result["container"],
                "pcm": result["pcm"],
                "sim_kpis": {
                    "safe_hold_hr": result["sim"]["safe_hold_hr"],
                    "final_temp_c": result["sim"]["final_temp_c"],
                    "max_temp_c": result["sim"]["max_temp_c"],
                    "min_temp_c": result["sim"]["min_temp_c"],
                    "viability_pct": result["sim"]["viability_pct"],
                    "in_safe_pct": result["sim"]["in_safe_pct"],
                    "total_heat_kj": result["sim"]["total_heat_kj"],
                }
            })
        ))
        conn.commit()
        return cur.lastrowid


init_db()


# ==============================================================================
# 3. CORE PHYSICAL & BIOMEDICAL MODELS
# ==============================================================================

class Container:
    """تصميم الصندوق وحساب الأبعاد والطبقات الهجينة والمقاومة والسعة الحرارية."""
    def __init__(self, name="Custom Design", length_cm=32.0, width_cm=26.0, height_cm=26.0,
                 material="Polyurethane Foam (PU)", thickness_cm=4.0, num_layers=1,
                 layers=None, coating="Standard Medical (طبي قياسي)",
                 gasket_bridge_w_k=0.045, outer_absorptivity=None):
        self.name = name
        self.length_cm = max(12.0, float(length_cm))
        self.width_cm = max(12.0, float(width_cm))
        self.height_cm = max(12.0, float(height_cm))
        self.material = material if material in INSULATION_MATERIALS else "Polyurethane Foam (PU)"
        self.thickness_cm = max(0.5, float(thickness_cm))
        self.num_layers = max(1, min(3, int(num_layers)))

        if layers and isinstance(layers, list) and len(layers) > 0:
            clean_layers = []
            for lay in layers[:3]:
                mat = lay.get("material", self.material)
                if mat not in INSULATION_MATERIALS:
                    mat = self.material
                th = max(0.5, min(20.0, float(lay.get("thickness_cm", self.thickness_cm))))
                clean_layers.append({"material": mat, "thickness_cm": th})
            self.layers_spec = clean_layers
            self.num_layers = len(clean_layers)
            self.material = clean_layers[0]["material"]
            self.thickness_cm = sum(l["thickness_cm"] for l in clean_layers) / len(clean_layers)
        else:
            self.layers_spec = [{"material": self.material, "thickness_cm": self.thickness_cm} for _ in range(self.num_layers)]

        coat_props = SURFACE_COATINGS.get(coating, SURFACE_COATINGS["Standard Medical (طبي قياسي)"])
        self.coating = coating if coating in SURFACE_COATINGS else "Standard Medical (طبي قياسي)"
        self.outer_emissivity = coat_props["emissivity"]
        self.outer_absorptivity = float(outer_absorptivity) if outer_absorptivity is not None else coat_props["absorptivity"]
        self.gasket_bridge_w_k = max(0.005, float(gasket_bridge_w_k))
        self.r_contact_spec = 0.0035  # m²·K/W per layer interface
        self.shell_mass_kg = 2.1
        self.shell_cost_usd = 38.0

    def get_material_props(self, material_name=None):
        return INSULATION_MATERIALS[material_name or self.material]

    def get_inner_dims_m(self):
        return (self.length_cm / 100.0, self.width_cm / 100.0, self.height_cm / 100.0)

    def get_layer_geometries_m(self):
        L, W, H = self.get_inner_dims_m()
        layers = []
        curr_L, curr_W, curr_H = L, W, H
        for idx, spec in enumerate(self.layers_spec):
            t_m = spec["thickness_cm"] / 100.0
            mat_name = spec["material"]
            props = INSULATION_MATERIALS[mat_name]
            next_L, next_W, next_H = curr_L + 2.0 * t_m, curr_W + 2.0 * t_m, curr_H + 2.0 * t_m
            a_in = 2.0 * (curr_L * curr_W + curr_L * curr_H + curr_W * curr_H)
            a_out = 2.0 * (next_L * next_W + next_L * next_H + next_W * next_H)
            a_mean = math.sqrt(a_in * a_out)
            vol = (next_L * next_W * next_H) - (curr_L * curr_W * curr_H)
            mass_kg = vol * props["density"]
            c_th_jk = mass_kg * props["cp"]
            r_cond = t_m / (props["k"] * a_mean)
            r_contact_next = (self.r_contact_spec / a_out) if idx < len(self.layers_spec) - 1 else 0.0
            layers.append({
                "layer_index": idx + 1,
                "material": mat_name,
                "k": props["k"],
                "density": props["density"],
                "cp": props["cp"],
                "inner_dims": (curr_L, curr_W, curr_H),
                "outer_dims": (next_L, next_W, next_H),
                "thickness_m": t_m,
                "thickness_cm": spec["thickness_cm"],
                "a_in": a_in,
                "a_out": a_out,
                "a_mean": a_mean,
                "volume_m3": vol,
                "mass_kg": mass_kg,
                "c_th_jk": c_th_jk,
                "r_cond": r_cond,
                "r_contact_next": r_contact_next,
                "cost_usd": mass_kg * props["cost_per_kg"],
            })
            curr_L, curr_W, curr_H = next_L, next_W, next_H
        return layers

    def get_outer_dims_m(self):
        return self.get_layer_geometries_m()[-1]["outer_dims"]

    def inner_surface_area(self):
        L, W, H = self.get_inner_dims_m()
        return 2.0 * (L * W + L * H + W * H)

    def outer_surface_area(self):
        L, W, H = self.get_outer_dims_m()
        return 2.0 * (L * W + L * H + W * H)

    def top_surface_area(self):
        L, W, _ = self.get_outer_dims_m()
        return L * W

    def bottom_surface_area(self):
        L, W, _ = self.get_outer_dims_m()
        return L * W

    def face_area_fractions(self):
        L, W, H = self.get_outer_dims_m()
        a_top = L * W
        a_bot = L * W
        a_tot = 2.0 * (L * W + L * H + W * H)
        f_top = a_top / a_tot
        f_bot = a_bot / a_tot
        f_side = max(0.05, 1.0 - f_top - f_bot)
        return f_top, f_side, f_bot

    def inner_volume_liters(self):
        L, W, H = self.get_inner_dims_m()
        return L * W * H * 1000.0

    def total_thickness_cm(self):
        return sum(spec["thickness_cm"] for spec in self.layers_spec)

    def conductive_resistance(self):
        geos = self.get_layer_geometries_m()
        r_cond = sum(g["r_cond"] + g["r_contact_next"] for g in geos)
        return 1.0 / ((1.0 / r_cond) + self.gasket_bridge_w_k)

    def total_thermal_resistance(self, h_in=5.0, h_out=12.0):
        return (1.0 / (h_in * self.inner_surface_area())) + self.conductive_resistance() + (1.0 / (h_out * self.outer_surface_area()))

    def overall_u_value(self, h_in=5.0, h_out=12.0):
        return 1.0 / (self.total_thermal_resistance(h_in, h_out) * self.outer_surface_area())

    def insulation_mass_kg(self):
        return sum(g["mass_kg"] for g in self.get_layer_geometries_m())

    def insulation_co2_kg(self):
        return sum(g["mass_kg"] * INSULATION_MATERIALS[g["material"]]["co2_per_kg"] for g in self.get_layer_geometries_m())

    def total_mass_kg(self, pcm_mass_kg=0.0, battery_mass_kg=0.0):
        return self.shell_mass_kg + self.insulation_mass_kg() + pcm_mass_kg + battery_mass_kg

    def estimated_cost_usd(self, pcm_enabled=False, pcm_mass_kg=0.0, peltier_cost_usd=0.0):
        ins_cost = sum(g["cost_usd"] for g in self.get_layer_geometries_m())
        layer_cost = (self.num_layers - 1) * 8.0
        pcm_cost = (pcm_mass_kg * 18.0 + 12.0) if pcm_enabled else 0.0
        return self.shell_cost_usd + ins_cost + layer_cost + pcm_cost + peltier_cost_usd

    def get_layer_breakdown(self):
        geos = self.get_layer_geometries_m()
        r_total_cond = sum(g["r_cond"] + g["r_contact_next"] for g in geos) or 1e-6
        return [
            {
                "layer_index": g["layer_index"],
                "material": g["material"],
                "thickness_cm": round(g["thickness_cm"], 2),
                "k_w_mk": g["k"],
                "r_cond_kw": round(g["r_cond"], 3),
                "r_share_pct": round((g["r_cond"] + g["r_contact_next"]) / r_total_cond * 100.0, 1),
                "mass_kg": round(g["mass_kg"], 2),
                "cost_usd": round(g["cost_usd"], 2),
            }
            for g in geos
        ]

    def check_volume_fit(self, organ_name, pcm_enabled=False, pcm_mass_kg=0.0, pcm_density_kg_m3=880.0):
        proto = ORGAN_PROTOCOLS[organ_name]
        inner_l = self.inner_volume_liters()
        organ_l = (proto["mass_kg"] / 1.05) + proto["solution_vol_l"]
        pcm_l = ((pcm_mass_kg / max(300.0, pcm_density_kg_m3)) * 1000.0 * 1.15) if pcm_enabled else 0.0
        used_l = organ_l + pcm_l
        remaining_l = inner_l - used_l
        fits = remaining_l >= 0.5
        warning = None
        if not fits:
            warning = (
                f"الحجم الداخلي ({inner_l:.1f} L) غير كافٍ للعضو والمحلول وعبوات الـ PCM "
                f"(المطلوب ≈ {used_l:.1f} L مع هامش هواء)."
            )
        return {
            "fits": fits,
            "inner_l": round(inner_l, 2),
            "organ_solution_l": round(organ_l, 2),
            "pcm_l": round(pcm_l, 2),
            "remaining_l": round(remaining_l, 2),
            "warning": warning,
        }


class PCMModel:
    """محاكاة مادة تغيير الطور: الطاقة الكامنة + المحسوسة + منحنى التحول الطوري."""
    def __init__(self, enabled=True, mass_kg=1.5, t_melt_c=4.5, latent_heat_kj_kg=220.0,
                 specific_heat_kj_kgk=2.1, preset="Custom PCM", init_temp_c=None,
                 buffer_r_kw=0.06, density_kg_m3=880.0):
        self.enabled = bool(enabled)
        self.preset = preset if preset in PCM_PRESETS else "Custom PCM"
        self.mass_kg = max(0.1, float(mass_kg))
        self.t_melt_c = float(t_melt_c)
        self.latent_heat_kj_kg = max(10.0, float(latent_heat_kj_kg))
        self.specific_heat_kj_kgk = max(0.5, float(specific_heat_kj_kgk))
        self.density_kg_m3 = max(500.0, float(density_kg_m3))
        self.init_temp_c = float(init_temp_c) if init_temp_c is not None else None
        self.buffer_r_kw = max(0.0, float(buffer_r_kw))
        self.mushy_half_band = 0.35

    def coupling_resistance_kw(self):
        return max(0.05, 0.10 + self.buffer_r_kw)

    def total_latent_capacity_kj(self):
        return (self.mass_kg * self.latent_heat_kj_kg) if self.enabled else 0.0

    def total_latent_capacity_j(self):
        return self.total_latent_capacity_kj() * 1000.0

    def sensible_heat_capacity_j_k(self):
        return self.mass_kg * (self.specific_heat_kj_kgk * 1000.0)

    def enthalpy_from_temp(self, temp_c):
        c_sens = self.sensible_heat_capacity_j_k()
        t1, t2 = self.t_melt_c - self.mushy_half_band, self.t_melt_c + self.mushy_half_band
        L_tot = self.total_latent_capacity_j()
        if temp_c <= t1:
            return c_sens * temp_c
        elif temp_c >= t2:
            return c_sens * temp_c + L_tot
        frac = (temp_c - t1) / (t2 - t1)
        return c_sens * temp_c + frac * L_tot

    def temp_and_melt_from_enthalpy(self, enthalpy_j):
        c_sens = self.sensible_heat_capacity_j_k()
        t1, t2 = self.t_melt_c - self.mushy_half_band, self.t_melt_c + self.mushy_half_band
        L_tot = self.total_latent_capacity_j()
        h1, h2 = c_sens * t1, c_sens * t2 + L_tot
        if enthalpy_j <= h1:
            return enthalpy_j / c_sens, 0.0
        elif enthalpy_j >= h2:
            return (enthalpy_j - L_tot) / c_sens, 1.0
        frac = (enthalpy_j - h1) / (h2 - h1)
        return t1 + frac * (t2 - t1), max(0.0, min(1.0, frac))

    def phase_label(self, melt_frac):
        if not self.enabled:
            return "Disabled"
        if melt_frac <= 0.01:
            return "Solid (صلب)"
        if melt_frac >= 0.99:
            return "Liquid (سائل - مستنفد)"
        return "Phase Transition (انصهار / طاقة كامنة)"


class PeltierModel:
    """وحدة التبريد الكهروحراري النشط الاحتياطية (TEC + Battery)."""
    def __init__(self, enabled=False, max_cooling_w=18.0, set_point_c=5.5,
                 cop=0.55, battery_wh=140.0):
        self.enabled = bool(enabled)
        self.max_cooling_w = max(2.0, float(max_cooling_w))
        self.set_point_c = float(set_point_c)
        self.cop = max(0.2, min(1.5, float(cop)))
        self.battery_wh = max(10.0, float(battery_wh))
        self.battery_j_total = self.battery_wh * 3600.0
        self.battery_mass_kg = round(0.45 + (self.battery_wh / 160.0), 2) if self.enabled else 0.0
        self.cost_usd = round(55.0 + self.battery_wh * 0.45, 2) if self.enabled else 0.0


class TransportModel:
    """محاكاة ظروف الرحلة، التأخير، الإشعاع، القاع الساخن، الاهتزاز، وفتح الغطاء."""
    def __init__(self, waypoints=None, delay_hours=0.0, solar_irradiance_wm2=250.0,
                 transport_mode="stationary", ground_contact=True, ground_delta_c=10.0,
                 lid_openings=None):
        self.waypoints = waypoints if waypoints else [(0.0, 20.0), (2.0, 30.0), (4.0, 35.0), (6.0, 25.0)]
        self.waypoints = sorted([(float(t), float(temp)) for t, temp in self.waypoints], key=lambda x: x[0])
        self.delay_hours = max(0.0, float(delay_hours))
        self.solar_irradiance_wm2 = max(0.0, float(solar_irradiance_wm2))
        self.transport_mode = transport_mode if transport_mode in TRANSPORT_MODES else "stationary"
        self.ground_contact = bool(ground_contact)
        self.ground_delta_c = float(ground_delta_c)
        self.lid_openings = []
        if lid_openings:
            for item in lid_openings:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    self.lid_openings.append((max(0.0, float(item[0])), max(0.5, min(20.0, float(item[1])))))
                elif isinstance(item, dict):
                    self.lid_openings.append((max(0.0, float(item.get("time_hr", 2.0))),
                                              max(0.5, min(20.0, float(item.get("duration_min", 2.0))))))

    def total_duration_hours(self):
        return (self.waypoints[-1][0] if self.waypoints else 6.0) + self.delay_hours

    def mode_props(self):
        return TRANSPORT_MODES[self.transport_mode]

    def ambient_temperature_at(self, time_hours):
        times = [w[0] for w in self.waypoints]
        temps = [w[1] for w in self.waypoints]
        if time_hours >= times[-1]:
            return temps[-1] + (3.5 if self.delay_hours > 0 and time_hours > times[-1] else 0.0)
        if HAS_SCIPY and len(times) >= 2:
            return float(interp1d(times, temps, kind="linear", fill_value="extrapolate")(time_hours))
        return float(np.interp(time_hours, times, temps))

    def ground_temperature_at(self, t_amb_c):
        if not self.ground_contact:
            return t_amb_c
        solar_boost = (self.solar_irradiance_wm2 / 600.0) * self.ground_delta_c
        return t_amb_c + solar_boost

    def is_lid_open_at(self, time_hours):
        for t_open, dur_min in self.lid_openings:
            if t_open <= time_hours <= (t_open + dur_min / 60.0):
                return True
        return False


class ThermalModel:
    """حساب التبادل الحراري السطحي لكل واجهة (العلوي، الجوانب، القاع): الحمل + الإشعاع + الشمس + التوصيل."""
    def __init__(self, container: Container, h_in=5.0, h_out=12.0, solar_wm2=250.0,
                 ground_contact=True):
        self.container = container
        self.h_in = float(h_in)
        self.h_out = float(h_out)
        self.solar_wm2 = max(0.0, float(solar_wm2))
        self.ground_contact = bool(ground_contact)

    def _solve_single_face(self, area_m2, g_wall_face, g_gasket_face, t_outer_node_c,
                           t_box_c, t_amb_c, q_solar_face=0.0, is_ground=False,
                           t_ground_c=25.0, t_guess=None):
        eps = self.container.outer_emissivity
        t_amb_k = t_amb_c + 273.15
        h_ground = 30.0
        g_conv = (h_ground * area_m2) if is_ground else (self.h_out * area_m2)
        t_ext = t_ground_c if is_ground else t_amb_c
        t_surf = t_guess if t_guess is not None else (t_ext - 0.08 * (t_ext - t_box_c))

        for _ in range(5):
            t_surf_k = t_surf + 273.15
            g_rad = 0.0 if is_ground else (eps * SIGMA_SB * (t_amb_k**2 + t_surf_k**2) * (t_amb_k + t_surf_k) * area_m2)
            denom = g_conv + g_rad + g_wall_face + g_gasket_face
            num = (
                (g_conv + g_rad) * t_ext
                + q_solar_face
                + g_wall_face * t_outer_node_c
                + g_gasket_face * t_box_c
            )
            t_surf_new = num / max(1e-9, denom)
            t_surf = 0.7 * t_surf_new + 0.3 * t_surf

        t_surf_k = t_surf + 273.15
        q_conv = 0.0 if is_ground else g_conv * (t_amb_c - t_surf)
        q_rad = 0.0 if is_ground else eps * SIGMA_SB * area_m2 * (t_amb_k**4 - t_surf_k**4)
        q_ground = (g_conv * (t_ground_c - t_surf)) if is_ground else 0.0
        q_wall_in = g_wall_face * (t_surf - t_outer_node_c)
        q_gasket = g_gasket_face * (t_surf - t_box_c)
        return {
            "t_surf_c": t_surf,
            "q_wall_w": q_wall_in,
            "q_gasket_w": q_gasket,
            "q_conv_w": q_conv,
            "q_rad_w": q_rad,
            "q_solar_w": q_solar_face,
            "q_ground_w": q_ground,
        }

    def solve_multiface_balance(self, t_outer_node_c, t_top_zone_c, r_wall_out, g_gasket,
                                t_amb_c, t_ground_c, guesses=None):
        a_out = self.container.outer_surface_area()
        a_top = self.container.top_surface_area()
        a_bot = self.container.bottom_surface_area()
        a_side = max(1e-4, a_out - a_top - a_bot)
        f_top, f_side, f_bot = self.container.face_area_fractions()

        g_wall_tot = 1.0 / max(1e-6, r_wall_out)
        q_solar_top = self.container.outer_absorptivity * self.solar_wm2 * a_top
        g0 = guesses or {}

        top_res = self._solve_single_face(
            a_top, f_top * g_wall_tot, g_gasket, t_outer_node_c, t_top_zone_c,
            t_amb_c, q_solar_face=q_solar_top, is_ground=False, t_guess=g0.get("top")
        )
        side_res = self._solve_single_face(
            a_side, f_side * g_wall_tot, 0.0, t_outer_node_c, t_top_zone_c,
            t_amb_c, q_solar_face=0.0, is_ground=False, t_guess=g0.get("side")
        )
        bot_res = self._solve_single_face(
            a_bot, f_bot * g_wall_tot, 0.0, t_outer_node_c, t_top_zone_c,
            t_amb_c, q_solar_face=0.0, is_ground=self.ground_contact,
            t_ground_c=t_ground_c, t_guess=g0.get("bot")
        )

        t_surf_avg = f_top * top_res["t_surf_c"] + f_side * side_res["t_surf_c"] + f_bot * bot_res["t_surf_c"]
        q_wall_tot = top_res["q_wall_w"] + side_res["q_wall_w"] + bot_res["q_wall_w"]
        q_gask_tot = top_res["q_gasket_w"]

        return {
            "t_surf_c": t_surf_avg,
            "t_surf_top": top_res["t_surf_c"],
            "t_surf_side": side_res["t_surf_c"],
            "t_surf_bot": bot_res["t_surf_c"],
            "q_total_w": q_wall_tot + q_gask_tot,
            "q_wall_w": q_wall_tot,
            "q_gasket_w": q_gask_tot,
            "q_conv_w": top_res["q_conv_w"] + side_res["q_conv_w"] + bot_res["q_conv_w"],
            "q_rad_w": top_res["q_rad_w"] + side_res["q_rad_w"] + bot_res["q_rad_w"],
            "q_solar_w": top_res["q_solar_w"],
            "q_ground_w": bot_res["q_ground_w"],
        }

    def solve_steady_flux(self, t_box_c, t_amb_c, t_ground_c=None):
        r_internal = (1.0 / (self.h_in * self.container.inner_surface_area())) + self.container.conductive_resistance()
        return self.solve_multiface_balance(
            t_outer_node_c=t_box_c, t_top_zone_c=t_box_c,
            r_wall_out=r_internal, g_gasket=0.0,
            t_amb_c=t_amb_c, t_ground_c=t_ground_c if t_ground_c is not None else t_amb_c
        )


# ==============================================================================
# 4. AI PREDICTIVE THERMAL WARNING ENGINE (Walk-Forward Ridge ML + Anomalies)
# ==============================================================================

class AIPredictiveEngine:
    """
    نموذج تعلم آلي فيزيائي (Walk-Forward Ridge Regression) بدون تسريب بيانات مستقبلية:
    - يتنبأ بدرجة الحرارة بعد 20 دقيقة انطلاقاً من حالة النظام ومعدلات التغير.
    - يقارن توقعات الـ AI بالنتائج الفعلية للنموذج الفيزيائي لحساب RMSE / MAE / R².
    - يكتشف الشذوذ الحراري (مثل فتح الغطاء أو نفاذ الـ PCM) ويطلق إنذاراً مبكراً.
    """
    @staticmethod
    def _build_features(t_s, dt_rate, t_amb, t_surf, t_pcm, solar_norm):
        return np.array([
            1.0,
            t_s,
            dt_rate,
            t_amb - t_s,
            t_surf - t_s,
            t_pcm - t_s,
            solar_norm,
        ], dtype=float)

    @classmethod
    def run(cls, times_hr, t_box_actual, t_sensor, t_amb, t_surf, t_pcm, melt_frac,
            solar_wm2, safe_min, safe_max, lid_open_flags=None):
        n = len(times_hr)
        lead_hr = 20.0 / 60.0  # +20 minutes
        if n < 6:
            return {
                "lead_min": 20,
                "t_pred_20m": t_box_actual.tolist(),
                "mae_c": 0.0, "rmse_c": 0.0, "r2": 1.0, "max_error_c": 0.0,
                "early_warning_hr": None, "early_warning_msg": "Insufficient telemetry",
                "anomalies": [], "slope_c_per_hr": 0.0, "predicted_hours_to_breach": None,
            }

        dt_step_hr = max(1e-4, float(times_hr[1] - times_hr[0]))
        k_lead = max(1, int(round(lead_hr / dt_step_hr)))
        solar_norm = float(solar_wm2) / 1000.0

        # Build feature matrix X[i]
        X = np.zeros((n, 7), dtype=float)
        for i in range(n):
            prev = max(0, i - 2)
            dt_r = (t_sensor[i] - t_sensor[prev]) / max(dt_step_hr, times_hr[i] - times_hr[prev])
            X[i] = cls._build_features(t_sensor[i], dt_r, t_amb[i], t_surf[i], t_pcm[i], solar_norm)

        # Walk-forward prediction: at step i, train ONLY on samples j where (j + k_lead <= i)
        t_pred_20m = np.zeros(n, dtype=float)
        lam = 1.5
        prior_w = np.array([0.0, 0.0, 0.30, 0.025, 0.01, 0.04, 0.05], dtype=float)

        for i in range(n):
            max_train_idx = i - k_lead
            if max_train_idx >= 8:
                X_tr = X[:max_train_idx + 1]
                y_tr = t_sensor[k_lead:max_train_idx + 1 + k_lead] - t_sensor[:max_train_idx + 1]
                XtX = X_tr.T @ X_tr + lam * np.eye(7)
                Xty = X_tr.T @ y_tr + lam * prior_w
                w = np.linalg.solve(XtX, Xty)
                delta_hat = float(X[i] @ w)
            else:
                # Physics-informed prior for early trip before 20m window fills
                delta_hat = float(X[i] @ prior_w)
            t_pred_20m[i] = float(t_sensor[i] + max(-4.0, min(6.0, delta_hat)))

        # Compare AI forecast made at time t_i against ACTUAL physics at (t_i + 20 min)
        if n > k_lead + 2:
            y_true_fut = t_box_actual[k_lead:]
            y_hat_fut = t_pred_20m[:-k_lead]
            errs = y_true_fut - y_hat_fut
            mae_c = float(np.mean(np.abs(errs)))
            rmse_c = float(np.sqrt(np.mean(errs ** 2)))
            max_err_c = float(np.max(np.abs(errs)))
            ss_res = float(np.sum(errs ** 2))
            ss_tot = float(np.sum((y_true_fut - np.mean(y_true_fut)) ** 2))
            if ss_tot < 0.05:
                r2 = round(max(0.0, 1.0 - rmse_c), 4)
            else:
                r2 = round(max(-1.0, 1.0 - ss_res / ss_tot), 4)
        else:
            mae_c, rmse_c, max_err_c, r2 = 0.0, 0.0, 0.0, 1.0

        # Early Warning Detection (first timestamp where AI predicts breach within 20 min)
        early_warn_hr = None
        early_warn_msg = "✓ لا توجد تنبيهات مبكرة؛ المنحنى المتوقع مستقر ضمن النطاق الآمن."
        for i in range(n):
            if t_pred_20m[i] >= (safe_max - 0.25) and t_box_actual[i] < safe_max:
                early_warn_hr = round(float(times_hr[i]), 2)
                early_warn_msg = (
                    f"⚠️ إنذار مبكر عند الساعة {early_warn_hr}h: يتوقع الذكاء الاصطناعي "
                    f"وصول الحرارة إلى {t_pred_20m[i]:.2f}°C خلال 20 دقيقة (قبل تجاوز الحد الأعلى {safe_max}°C)."
                )
                break
            if t_pred_20m[i] <= (safe_min + 0.25) and t_box_actual[i] > safe_min:
                early_warn_hr = round(float(times_hr[i]), 2)
                early_warn_msg = (
                    f"❄️ إنذار تجمد مبكر عند الساعة {early_warn_hr}h: يتوقع انخفاض الحرارة إلى "
                    f"{t_pred_20m[i]:.2f}°C خلال 20 دقيقة."
                )
                break

        # Thermal Anomaly Detection (unexpected slope jumps / PCM exhaustion / lid events)
        anomalies = []
        rates = np.diff(t_sensor) / max(1e-4, dt_step_hr)
        if len(rates) >= 8:
            med_rate = float(np.median(rates))
            mad_rate = max(0.18, float(np.median(np.abs(rates - med_rate))) * 1.4826)
            last_anom_hr = -1.0
            for idx in range(2, len(rates)):
                hr_now = float(times_hr[idx + 1])
                z_score = abs(rates[idx] - med_rate) / mad_rate
                if z_score > 3.2 and abs(rates[idx]) > 0.7 and (hr_now - last_anom_hr) > 0.35:
                    reason = "ارتفاع مفاجئ في معدل التسخين"
                    if lid_open_flags is not None and lid_open_flags[idx + 1]:
                        reason = "صدمة حرارية بسبب فتح الغطاء"
                    elif melt_frac[idx + 1] >= 0.98 and melt_frac[max(0, idx - 3)] < 0.98:
                        reason = "استنفاذ الطاقة الكامنة للـ PCM (تحول كامل لسائل)"
                    anomalies.append({
                        "time_hr": round(hr_now, 2),
                        "rate_c_hr": round(float(rates[idx]), 2),
                        "z_score": round(float(z_score), 1),
                        "type": reason,
                    })
                    last_anom_hr = hr_now

        # End-of-trip Time-To-Breach from AI
        end_rate = (t_pred_20m[-1] - t_sensor[-1]) / lead_hr
        if t_box_actual[-1] > safe_max or t_box_actual[-1] < safe_min:
            ttb_hr = 0.0
        elif end_rate > 0.05:
            ttb_hr = round(float((safe_max - t_box_actual[-1]) / end_rate), 2)
        elif end_rate < -0.05:
            ttb_hr = round(float((t_box_actual[-1] - safe_min) / abs(end_rate)), 2)
        else:
            ttb_hr = None

        return {
            "lead_min": 20,
            "t_pred_20m": np.round(t_pred_20m, 2).tolist(),
            "mae_c": round(mae_c, 3),
            "rmse_c": round(rmse_c, 3),
            "r2": r2,
            "max_error_c": round(max_err_c, 3),
            "early_warning_hr": early_warn_hr,
            "early_warning_msg": early_warn_msg,
            "anomalies": anomalies[:6],
            "slope_c_per_hr": round(float(end_rate), 3),
            "predicted_hours_to_breach": ttb_hr,
        }


# ==============================================================================
# 5. ENERGY BALANCE & SPATIAL DIGITAL TWIN ENGINE
# ==============================================================================

class EnergyBalance:
    """
    محرك اتزان الطاقة (RK4 Sub-stepped) + نموذج مكاني متعدد المناطق (Top/Side/Bot/Organ Core/Surf)
    + التحقق من القانون الأول للديناميكا الحرارية (ΔU = Q_in - Q_out) + خريطة 2D FDM حقيقية.
    """
    def __init__(self, container: Container, thermal_model: ThermalModel, pcm_model: PCMModel,
                 organ_name="Heart (القلب)", peltier_model: PeltierModel = None):
        self.container = container
        self.thermal_model = thermal_model
        self.pcm_model = pcm_model
        self.organ_name = organ_name
        self.peltier_model = peltier_model if peltier_model is not None else PeltierModel(enabled=False)

    def _build_2d_fdm_setup(self, grid_n=28):
        L_in, _, H_in = self.container.get_inner_dims_m()
        L_out, _, H_out = self.container.get_outer_dims_m()
        geos = self.container.get_layer_geometries_m()

        x = np.linspace(-L_out * 0.58, L_out * 0.58, grid_n)
        y = np.linspace(-H_out * 0.58, H_out * 0.58, grid_n)
        dx = x[1] - x[0]
        dy = y[1] - y[0]
        X, Y = np.meshgrid(x, y)

        inside_mask = (np.abs(X) <= L_in / 2.0) & (np.abs(Y) <= H_in / 2.0)
        outside_mask = (np.abs(X) > L_out / 2.0) | (np.abs(Y) > H_out / 2.0)
        wall_mask = (~inside_mask) & (~outside_mask)

        # Organ core & surface ellipse in the center of the cavity
        organ_core_mask = inside_mask & (((X / (L_in * 0.16)) ** 2 + (Y / (H_in * 0.18)) ** 2) <= 1.0)
        organ_surf_mask = inside_mask & (~organ_core_mask) & (((X / (L_in * 0.25)) ** 2 + (Y / (H_in * 0.27)) ** 2) <= 1.0)

        pcm_mask = np.zeros_like(inside_mask, dtype=bool)
        if self.pcm_model.enabled:
            pcm_mask = inside_mask & (np.abs(X) > L_in * 0.34) & (np.abs(Y) < H_in * 0.38)

        k_grid = np.ones_like(X) * 0.025
        for g in geos:
            Li, _, Hi = g["inner_dims"]
            Lo, _, Ho = g["outer_dims"]
            lay_mask = (
                ((np.abs(X) > Li / 2.0) | (np.abs(Y) > Hi / 2.0))
                & (np.abs(X) <= Lo / 2.0) & (np.abs(Y) <= Ho / 2.0)
            )
            k_grid[lay_mask] = g["k"]
        k_grid[inside_mask] = 0.28  # internal cavity fluid/air effective conduction
        k_grid[outside_mask] = 1.0

        k_e = np.roll(k_grid, -1, axis=1)
        k_w = np.roll(k_grid, 1, axis=1)
        k_n = np.roll(k_grid, -1, axis=0)
        k_s = np.roll(k_grid, 1, axis=0)

        w_e = (2.0 * k_grid * k_e / np.maximum(1e-9, k_grid + k_e)) * (dy / dx)
        w_w = (2.0 * k_grid * k_w / np.maximum(1e-9, k_grid + k_w)) * (dy / dx)
        w_n = (2.0 * k_grid * k_n / np.maximum(1e-9, k_grid + k_n)) * (dx / dy)
        w_s = (2.0 * k_grid * k_s / np.maximum(1e-9, k_grid + k_s)) * (dx / dy)
        w_sum = np.maximum(1e-9, w_e + w_w + w_n + w_s)

        top_outside = outside_mask & (Y > H_out / 2.0)
        bot_outside = outside_mask & (Y < -H_out / 2.0)
        side_outside = outside_mask & (~top_outside) & (~bot_outside)

        # Inner boundary ring masks for spatial interior zone coupling
        inner_top_band = inside_mask & (Y >= H_in * 0.34)
        inner_bot_band = inside_mask & (Y <= -H_in * 0.34)
        free_cavity = inside_mask & (~organ_core_mask) & (~organ_surf_mask) & (~pcm_mask)

        return {
            "grid_n": grid_n,
            "top_outside": top_outside, "bot_outside": bot_outside, "side_outside": side_outside,
            "wall_mask": wall_mask,
            "free_cavity": free_cavity,
            "inner_top_band": inner_top_band, "inner_bot_band": inner_bot_band,
            "organ_core_mask": organ_core_mask, "organ_surf_mask": organ_surf_mask,
            "pcm_mask": pcm_mask,
            "w_e": w_e, "w_w": w_w, "w_n": w_n, "w_s": w_s, "w_sum": w_sum,
        }

    def _solve_2d_fdm_frame(self, fdm, t_core, t_org_surf, t_top_z, t_side_z, t_bot_z,
                            t_pcm_c, t_surf_top, t_surf_side, t_surf_bot):
        T = np.full((fdm["grid_n"], fdm["grid_n"]), float(t_side_z))
        T[fdm["top_outside"]] = t_surf_top
        T[fdm["side_outside"]] = t_surf_side
        T[fdm["bot_outside"]] = t_surf_bot
        T[fdm["wall_mask"]] = 0.5 * (t_side_z + t_surf_side)

        T[fdm["free_cavity"]] = t_side_z
        T[fdm["inner_top_band"]] = t_top_z
        T[fdm["inner_bot_band"]] = t_bot_z
        T[fdm["organ_surf_mask"]] = t_org_surf
        T[fdm["organ_core_mask"]] = t_core
        if self.pcm_model.enabled:
            T[fdm["pcm_mask"]] = t_pcm_c

        solve_mask = fdm["wall_mask"] | (fdm["free_cavity"] & (~fdm["inner_top_band"]) & (~fdm["inner_bot_band"]))
        w_e, w_w, w_n, w_s, w_sum = fdm["w_e"], fdm["w_w"], fdm["w_n"], fdm["w_s"], fdm["w_sum"]

        for _ in range(26):
            t_new = (
                w_e * np.roll(T, -1, axis=1)
                + w_w * np.roll(T, 1, axis=1)
                + w_n * np.roll(T, -1, axis=0)
                + w_s * np.roll(T, 1, axis=0)
            ) / w_sum
            T[solve_mask] = t_new[solve_mask]

        return np.round(T, 1).tolist()

    def run(self, duration_hours=8.0, t_init_c=4.0, ambient_const_c=30.0,
            transport_model: TransportModel = None, dt_seconds=30.0,
            compute_heatmaps=True, seed=42):
        proto = ORGAN_PROTOCOLS[self.organ_name]
        c_payload = proto["mass_kg"] * proto["cp_j_kgk"] + proto["solution_vol_l"] * 4180.0 + 600.0
        c_core = 0.70 * c_payload
        c_surf = 0.30 * c_payload
        r_core_surf = max(0.15, 0.28 * (proto["mass_kg"] / 2.2) ** 0.33)
        q_metabolic = proto.get("metabolic_w", 0.08)

        geos = self.container.get_layer_geometries_m()
        n_layers = len(geos)
        r_in_air = 1.0 / (self.thermal_model.h_in * self.container.inner_surface_area())
        g_gasket = self.container.gasket_bridge_w_k
        c_layers = [max(50.0, g["c_th_jk"]) for g in geos]
        f_top, f_side, f_bot = self.container.face_area_fractions()

        r_box_to_l0 = 0.65 * r_in_air + 0.5 * geos[0]["r_cond"]
        r_cav_to_org = 0.35 * r_in_air
        r_wall_tot = sum(g["r_cond"] + g["r_contact_next"] for g in geos) + r_in_air
        r_between = [
            0.5 * geos[m]["r_cond"] + geos[m]["r_contact_next"] + 0.5 * geos[m + 1]["r_cond"]
            for m in range(n_layers - 1)
        ]
        r_last_to_surf = 0.5 * geos[-1]["r_cond"]

        # Face conductances between l0 <-> zones <-> organ_surf / pcm
        g_w_zones = (f_top / r_box_to_l0, f_side / r_box_to_l0, f_bot / r_box_to_l0)
        g_o_zones = (f_top / r_cav_to_org, f_side / r_cav_to_org, f_bot / r_cav_to_org)
        r_pcm_coupling = self.pcm_model.coupling_resistance_kw()
        g_p_tot = (1.0 / r_pcm_coupling) if self.pcm_model.enabled else 0.0
        g_p_zones = (f_top * g_p_tot, f_side * g_p_tot, f_bot * g_p_tot)

        # Guaranteed RK4 stability sub-stepping
        taus = [
            r_core_surf * min(c_core, c_surf),
            (r_box_to_l0 + r_cav_to_org) * min(c_surf, c_layers[0]),
            r_last_to_surf * c_layers[-1],
        ]
        for m in range(n_layers - 1):
            taus.append(r_between[m] * min(c_layers[m], c_layers[m + 1]))
        if self.pcm_model.enabled:
            taus.append(r_pcm_coupling * min(c_surf, self.pcm_model.sensible_heat_capacity_j_k()))
        min_tau = max(1.0, min(taus))
        dt_sub_target = max(0.5, min(10.0, 0.25 * min_tau))
        n_sub = max(1, int(math.ceil(dt_seconds / dt_sub_target)))
        dt_sub = dt_seconds / n_sub

        n_steps = max(24, int((duration_hours * 3600.0) / dt_seconds))
        times_hr = np.zeros(n_steps + 1)
        t_box = np.zeros(n_steps + 1)
        t_org_surf_arr = np.zeros(n_steps + 1)
        t_amb = np.zeros(n_steps + 1)
        t_surf = np.zeros(n_steps + 1)
        t_surf_top_arr = np.zeros(n_steps + 1)
        t_surf_side_arr = np.zeros(n_steps + 1)
        t_surf_bot_arr = np.zeros(n_steps + 1)
        t_top_z_arr = np.zeros(n_steps + 1)
        t_side_z_arr = np.zeros(n_steps + 1)
        t_bot_z_arr = np.zeros(n_steps + 1)
        t_pcm = np.zeros(n_steps + 1)
        pcm_melt_frac = np.zeros(n_steps + 1)
        pcm_latent_kj_arr = np.zeros(n_steps + 1)
        pcm_sensible_kj_arr = np.zeros(n_steps + 1)

        q_total_arr = np.zeros(n_steps + 1)
        q_walls_arr = np.zeros(n_steps + 1)
        q_gasket_arr = np.zeros(n_steps + 1)
        q_pcm_arr = np.zeros(n_steps + 1)
        q_conv_arr = np.zeros(n_steps + 1)
        q_rad_arr = np.zeros(n_steps + 1)
        viability_arr = np.zeros(n_steps + 1)
        battery_pct_arr = np.zeros(n_steps + 1)
        lid_open_arr = np.zeros(n_steps + 1, dtype=bool)

        # Initial conditions
        t_core = float(t_init_c)
        t_org_surf = float(t_init_c)
        t_layers = [float(t_init_c) for _ in range(n_layers)]
        pcm_init = self.pcm_model.init_temp_c if self.pcm_model.init_temp_c is not None else t_init_c
        pcm_enthalpy_0 = self.pcm_model.enthalpy_from_temp(pcm_init) if self.pcm_model.enabled else 0.0
        pcm_enthalpy = pcm_enthalpy_0
        t_pcm_0, melt_0 = self.pcm_model.temp_and_melt_from_enthalpy(pcm_enthalpy_0) if self.pcm_model.enabled else (t_init_c, 0.0)
        battery_j = self.peltier_model.battery_j_total if self.peltier_model.enabled else 0.0

        # Cumulative Heat Tracking (both positive-in breakdown AND exact signed First-Law balance)
        cum_wall_j = 0.0
        cum_gasket_j = 0.0
        cum_lid_j = 0.0
        cum_metabolic_j = 0.0
        cum_pcm_j = 0.0
        cum_peltier_j = 0.0
        cum_solar_j = 0.0
        cum_ground_j = 0.0
        net_wall_outer_j = 0.0
        net_gasket_j = 0.0
        net_lid_j = 0.0
        net_metabolic_j = 0.0
        net_peltier_j = 0.0

        # Biological viability tracking
        safe_min, safe_max = proto["target_min"], proto["target_max"]
        max_cit_hr = proto["max_cit_hr"]
        q10 = proto["q10"]
        t_ref = proto["ideal_init"]
        cit_used_eq_hr = 0.0
        damage_index = 0.0
        cold_shock_detected = False

        fdm = self._build_2d_fdm_setup(20) if compute_heatmaps else None
        frame_indices = set(np.linspace(0, n_steps, 19, dtype=int).tolist()) if compute_heatmaps else set()
        heatmap_frames = []
        last_guesses = {}

        def solve_zones(tl0, tos, tp, ts_top, ts_side, ts_bot, ts_avg, q_gask, q_lid):
            # Local face bias sums to exactly zero across faces -> preserves 100% First Law closure!
            biases = (
                f_top * (ts_top - ts_avg) / r_wall_tot,
                f_side * (ts_side - ts_avg) / r_wall_tot,
                f_bot * (ts_bot - ts_avg) / r_wall_tot,
            )
            extras = (q_gask + q_lid + biases[0], biases[1], biases[2])
            tz = []
            q_w_to_z = 0.0
            q_z_to_org = 0.0
            q_z_to_pcm = 0.0
            for idx in range(3):
                gw, go, gp = g_w_zones[idx], g_o_zones[idx], g_p_zones[idx]
                t_zone = (gw * tl0 + go * tos + gp * tp + extras[idx]) / (gw + go + gp)
                tz.append(t_zone)
                q_w_to_z += gw * (tl0 - t_zone)
                q_z_to_org += go * (t_zone - tos)
                q_z_to_pcm += gp * (t_zone - tp)
            return tz[0], tz[1], tz[2], q_w_to_z, q_z_to_org, q_z_to_pcm

        def eval_rhs(tc, tos, hp, tl_list, bat_j, amb_c, gnd_c, lid_open):
            tp, _ = self.pcm_model.temp_and_melt_from_enthalpy(hp) if self.pcm_model.enabled else (tos, 0.0)
            # First pass for surface balance using current top-zone estimate
            surf_info = self.thermal_model.solve_multiface_balance(
                tl_list[-1], tos, r_last_to_surf, g_gasket, amb_c, gnd_c, guesses=last_guesses
            )
            q_lid = (0.38 * (amb_c - tos) + 12.0) if (lid_open and amb_c > tos) else 0.0
            tz_top, tz_side, tz_bot, q_l0_out, q_org_in, q_pcm = solve_zones(
                tl_list[0], tos, tp,
                surf_info["t_surf_top"], surf_info["t_surf_side"], surf_info["t_surf_bot"],
                surf_info["t_surf_c"], surf_info["q_gasket_w"], q_lid
            )

            # Active Peltier cooling on organ boundary
            q_pelt = 0.0
            p_elec = 0.0
            if self.peltier_model.enabled and bat_j > 0.0 and tos > self.peltier_model.set_point_c:
                frac = min(1.0, (tos - self.peltier_model.set_point_c) / 1.5)
                q_pelt = frac * self.peltier_model.max_cooling_w
                p_elec = q_pelt / self.peltier_model.cop

            q_surf_to_core = (tos - tc) / r_core_surf
            d_tc = (q_surf_to_core + q_metabolic) / c_core
            d_tos = (q_org_in - q_pelt - q_surf_to_core) / c_surf
            d_hp = q_pcm if self.pcm_model.enabled else 0.0
            d_bat = -p_elec

            d_tl = [0.0] * n_layers
            for m in range(n_layers):
                q_in_m = surf_info["q_wall_w"] if m == (n_layers - 1) else ((tl_list[m + 1] - tl_list[m]) / r_between[m])
                q_out_m = q_l0_out if m == 0 else ((tl_list[m] - tl_list[m - 1]) / r_between[m - 1])
                d_tl[m] = (q_in_m - q_out_m) / c_layers[m]

            return (
                d_tc, d_tos, d_hp, d_tl, d_bat,
                surf_info, q_l0_out, q_pcm, q_lid, q_pelt,
                tz_top, tz_side, tz_bot
            )

        for i in range(n_steps + 1):
            hr = (i * dt_seconds) / 3600.0
            times_hr[i] = hr
            amb_c = transport_model.ambient_temperature_at(hr) if transport_model is not None else float(ambient_const_c)
            gnd_c = transport_model.ground_temperature_at(amb_c) if transport_model is not None else amb_c
            lid_open = transport_model.is_lid_open_at(hr) if transport_model is not None else False
            t_amb[i] = amb_c
            lid_open_arr[i] = lid_open

            rhs_now = eval_rhs(t_core, t_org_surf, pcm_enthalpy, t_layers, battery_j, amb_c, gnd_c, lid_open)
            surf_now = rhs_now[5]
            last_guesses = {
                "top": surf_now["t_surf_top"],
                "side": surf_now["t_surf_side"],
                "bot": surf_now["t_surf_bot"],
            }

            t_box[i] = t_core
            t_org_surf_arr[i] = t_org_surf
            t_surf[i] = surf_now["t_surf_c"]
            t_surf_top_arr[i] = surf_now["t_surf_top"]
            t_surf_side_arr[i] = surf_now["t_surf_side"]
            t_surf_bot_arr[i] = surf_now["t_surf_bot"]
            t_top_z_arr[i] = rhs_now[10]
            t_side_z_arr[i] = rhs_now[11]
            t_bot_z_arr[i] = rhs_now[12]

            q_walls_arr[i] = rhs_now[6]
            q_gasket_arr[i] = surf_now["q_gasket_w"]
            q_total_arr[i] = rhs_now[6] + surf_now["q_gasket_w"] + rhs_now[8]
            q_pcm_arr[i] = rhs_now[7]
            q_conv_arr[i] = surf_now["q_conv_w"]
            q_rad_arr[i] = surf_now["q_rad_w"]

            if self.pcm_model.enabled:
                curr_t_pcm, melt_f = self.pcm_model.temp_and_melt_from_enthalpy(pcm_enthalpy)
                t_pcm[i] = curr_t_pcm
                pcm_melt_frac[i] = melt_f
                pcm_latent_kj_arr[i] = ((melt_f - melt_0) * self.pcm_model.total_latent_capacity_j()) / 1000.0
                pcm_sensible_kj_arr[i] = (self.pcm_model.sensible_heat_capacity_j_k() * (curr_t_pcm - t_pcm_0)) / 1000.0
                if curr_t_pcm < (safe_min - 0.5) and self.pcm_model.buffer_r_kw < 0.04:
                    cold_shock_detected = True
            else:
                t_pcm[i] = t_org_surf
                pcm_melt_frac[i] = 0.0

            viability_arr[i] = round(max(0.0, 100.0 * (1.0 - damage_index)), 1)
            battery_pct_arr[i] = round((battery_j / self.peltier_model.battery_j_total * 100.0), 1) if self.peltier_model.enabled else 0.0

            if compute_heatmaps and i in frame_indices:
                heatmap_frames.append({
                    "hr": round(hr, 2),
                    "t_box": round(float(t_core), 2),
                    "t_org_surf": round(float(t_org_surf), 2),
                    "t_top_zone": round(float(rhs_now[10]), 2),
                    "t_bot_zone": round(float(rhs_now[12]), 2),
                    "t_amb": round(float(amb_c), 2),
                    "t_surf": round(float(surf_now["t_surf_c"]), 2),
                    "t_pcm": round(float(t_pcm[i]), 2),
                    "q_w": round(float(q_total_arr[i]), 2),
                    "melt_frac": round(float(pcm_melt_frac[i]), 3),
                    "melt_pct": round(float(pcm_melt_frac[i] * 100.0), 1),
                    "viability_pct": viability_arr[i],
                    "field": self._solve_2d_fdm_frame(
                        fdm, t_core, t_org_surf, rhs_now[10], rhs_now[11], rhs_now[12],
                        t_pcm[i], surf_now["t_surf_top"], surf_now["t_surf_side"], surf_now["t_surf_bot"]
                    ),
                })

            if i < n_steps:
                dt_hr = dt_seconds / 3600.0
                q10_rate = q10 ** ((t_core - t_ref) / 10.0)
                cit_used_eq_hr += q10_rate * dt_hr
                base_wear = (q10_rate * dt_hr) / (max_cit_hr * 1.45)
                breach_wear = 0.0
                if t_core > safe_max:
                    breach_wear = 0.06 * ((t_core - safe_max) ** 1.25) * dt_hr
                elif t_core < safe_min:
                    breach_wear = 0.14 * ((safe_min - t_core) ** 1.4) * dt_hr
                damage_index = min(1.0, damage_index + base_wear + breach_wear)

                for s in range(n_sub):
                    sub_hr = hr + (s + 0.5) * (dt_sub / 3600.0)
                    a_c = transport_model.ambient_temperature_at(sub_hr) if transport_model is not None else float(ambient_const_c)
                    g_c = transport_model.ground_temperature_at(a_c) if transport_model is not None else a_c
                    l_open = transport_model.is_lid_open_at(sub_hr) if transport_model is not None else False

                    k1 = eval_rhs(t_core, t_org_surf, pcm_enthalpy, t_layers, battery_j, a_c, g_c, l_open)
                    k2 = eval_rhs(
                        t_core + 0.5 * dt_sub * k1[0],
                        t_org_surf + 0.5 * dt_sub * k1[1],
                        pcm_enthalpy + 0.5 * dt_sub * k1[2],
                        [t_layers[m] + 0.5 * dt_sub * k1[3][m] for m in range(n_layers)],
                        max(0.0, battery_j + 0.5 * dt_sub * k1[4]),
                        a_c, g_c, l_open,
                    )
                    k3 = eval_rhs(
                        t_core + 0.5 * dt_sub * k2[0],
                        t_org_surf + 0.5 * dt_sub * k2[1],
                        pcm_enthalpy + 0.5 * dt_sub * k2[2],
                        [t_layers[m] + 0.5 * dt_sub * k2[3][m] for m in range(n_layers)],
                        max(0.0, battery_j + 0.5 * dt_sub * k2[4]),
                        a_c, g_c, l_open,
                    )
                    k4 = eval_rhs(
                        t_core + dt_sub * k3[0],
                        t_org_surf + dt_sub * k3[1],
                        pcm_enthalpy + dt_sub * k3[2],
                        [t_layers[m] + dt_sub * k3[3][m] for m in range(n_layers)],
                        max(0.0, battery_j + dt_sub * k3[4]),
                        a_c, g_c, l_open,
                    )

                    t_core += (dt_sub / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
                    t_org_surf += (dt_sub / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
                    if self.pcm_model.enabled:
                        pcm_enthalpy += (dt_sub / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
                    for m in range(n_layers):
                        t_layers[m] += (dt_sub / 6.0) * (k1[3][m] + 2.0 * k2[3][m] + 2.0 * k3[3][m] + k4[3][m])
                    if self.peltier_model.enabled:
                        battery_j = max(0.0, battery_j + (dt_sub / 6.0) * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4]))

                    # RK4 weighted energy fluxes for exact First-Law conservation
                    w_outer = (k1[5]["q_wall_w"] + 2.0 * k2[5]["q_wall_w"] + 2.0 * k3[5]["q_wall_w"] + k4[5]["q_wall_w"]) / 6.0
                    w_gask = (k1[5]["q_gasket_w"] + 2.0 * k2[5]["q_gasket_w"] + 2.0 * k3[5]["q_gasket_w"] + k4[5]["q_gasket_w"]) / 6.0
                    w_lid = (k1[8] + 2.0 * k2[8] + 2.0 * k3[8] + k4[8]) / 6.0
                    w_pelt = (k1[9] + 2.0 * k2[9] + 2.0 * k3[9] + k4[9]) / 6.0

                    net_wall_outer_j += w_outer * dt_sub
                    net_gasket_j += w_gask * dt_sub
                    net_lid_j += w_lid * dt_sub
                    net_metabolic_j += q_metabolic * dt_sub
                    net_peltier_j += w_pelt * dt_sub

                    s_info = k2[5]
                    cum_wall_j += max(0.0, k2[6]) * dt_sub
                    cum_gasket_j += max(0.0, s_info["q_gasket_w"]) * dt_sub
                    cum_lid_j += max(0.0, k2[8]) * dt_sub
                    cum_metabolic_j += q_metabolic * dt_sub
                    cum_pcm_j += max(0.0, k2[7]) * dt_sub
                    cum_peltier_j += max(0.0, k2[9]) * dt_sub
                    cum_solar_j += max(0.0, s_info["q_solar_w"]) * dt_sub
                    cum_ground_j += max(0.0, s_info["q_ground_w"]) * dt_sub

        # First Law of Thermodynamics verification: ΔU = Q_in - Q_out
        delta_u_payload_kj = (c_core * (t_core - t_init_c) + c_surf * (t_org_surf - t_init_c)) / 1000.0
        delta_u_walls_kj = sum(c_layers[m] * (t_layers[m] - t_init_c) for m in range(n_layers)) / 1000.0
        delta_u_pcm_kj = ((pcm_enthalpy - pcm_enthalpy_0) / 1000.0) if self.pcm_model.enabled else 0.0
        delta_u_total_kj = delta_u_payload_kj + delta_u_walls_kj + delta_u_pcm_kj
        q_net_system_kj = (net_wall_outer_j + net_gasket_j + net_lid_j + net_metabolic_j - net_peltier_j) / 1000.0
        closure_error_kj = abs(delta_u_total_kj - q_net_system_kj)
        closure_error_pct = (closure_error_kj / max(1.0, abs(delta_u_total_kj), abs(q_net_system_kj))) * 100.0

        # Safe window check
        in_safe = (t_box >= safe_min) & (t_box <= safe_max)
        breach_idx = np.where(~in_safe)[0]
        if len(breach_idx) > 0:
            first_b = breach_idx[0]
            safe_hold_hr = float(times_hr[first_b])
            breach_type = "Freeze Breach (تجمد)" if t_box[first_b] < safe_min else "Heat Breach (سخونة)"
        else:
            safe_hold_hr = float(duration_hours)
            breach_type = "Safe (آمن طوال الرحلة)"

        total_heat_in_j = cum_wall_j + cum_gasket_j + cum_lid_j + cum_metabolic_j
        breakdown = self._build_heat_breakdown_and_advisor(
            cum_wall_j, cum_gasket_j, cum_lid_j, cum_metabolic_j,
            cum_pcm_j, cum_peltier_j, cum_solar_j, cum_ground_j,
            safe_hold_hr, duration_hours, breach_type, cold_shock_detected
        )
        cit_exceeded = bool(cit_used_eq_hr > max_cit_hr or duration_hours > max_cit_hr)
        cit_remaining_hr = round(max(0.0, max_cit_hr - cit_used_eq_hr), 2)
        effective_safe_hr = round(min(safe_hold_hr, max_cit_hr), 2)
        if cit_exceeded:
            breakdown["advisor"]["recommendations"].insert(
                0,
                f"Biological CIT Limit Exceeded: Eq. CIT ({cit_used_eq_hr:.1f}h) exceeds max limit ({max_cit_hr:.0f}h) for {self.organ_name}; shorten transit or use machine perfusion."
            )

        # IoT Sensor simulation + Real ML Predictive Thermal Warning (+20 min)
        rng = np.random.default_rng(seed)
        t_sensor = t_box + rng.normal(0.0, 0.12, size=len(t_box))
        ai_forecast = AIPredictiveEngine.run(
            times_hr=times_hr,
            t_box_actual=t_box,
            t_sensor=t_sensor,
            t_amb=t_amb,
            t_surf=t_surf,
            t_pcm=t_pcm,
            melt_frac=pcm_melt_frac,
            solar_wm2=self.thermal_model.solar_wm2,
            safe_min=safe_min,
            safe_max=safe_max,
            lid_open_flags=lid_open_arr,
        )

        # Spatial zones summary
        end_zones = {
            "Organ Core": round(float(t_core), 2),
            "Organ Surface": round(float(t_org_surf), 2),
            "Top / Lid & Gasket": round(float(t_top_z_arr[-1]), 2),
            "Side Walls": round(float(t_side_z_arr[-1]), 2),
            "Bottom / Floor": round(float(t_bot_z_arr[-1]), 2),
        }
        if self.pcm_model.enabled:
            end_zones["PCM Buffer"] = round(float(t_pcm[-1]), 2)
        hottest_zone = max(end_zones.items(), key=lambda x: x[1])[0]
        most_stable_zone = min(end_zones.items(), key=lambda x: x[1])[0]
        max_spatial_delta_c = round(max(end_zones.values()) - min(end_zones.values()), 2)

        plot_idx = np.linspace(0, n_steps, min(100, n_steps + 1), dtype=int)
        return {
            "times_hr": np.round(times_hr[plot_idx], 3).tolist(),
            "t_box": np.round(t_box[plot_idx], 2).tolist(),
            "t_organ_core": np.round(t_box[plot_idx], 2).tolist(),
            "t_organ_surf": np.round(t_org_surf_arr[plot_idx], 2).tolist(),
            "t_amb": np.round(t_amb[plot_idx], 2).tolist(),
            "t_surf": np.round(t_surf[plot_idx], 2).tolist(),
            "t_pcm": np.round(t_pcm[plot_idx], 2).tolist(),
            "t_sensor": np.round(t_sensor[plot_idx], 2).tolist(),
            "viability_curve": viability_arr[plot_idx].tolist(),
            "battery_pct_curve": battery_pct_arr[plot_idx].tolist(),
            "q_total_w": np.round(q_total_arr[plot_idx], 2).tolist(),
            "q_conv_w": np.round(q_conv_arr[plot_idx], 2).tolist(),
            "q_rad_w": np.round(q_rad_arr[plot_idx], 2).tolist(),
            "total_heat_kj": round(total_heat_in_j / 1000.0, 2),
            "final_temp_c": round(float(t_core), 2),
            "max_temp_c": round(float(np.max(t_box)), 2),
            "min_temp_c": round(float(np.min(t_box)), 2),
            "safe_hold_hr": round(safe_hold_hr, 2),
            "breach_type": breach_type,
            "safe_min": safe_min,
            "safe_max": safe_max,
            "in_safe_pct": round(float(np.mean(in_safe) * 100.0), 1),
            "pcm_melt_end_pct": round(float(pcm_melt_frac[-1] * 100.0), 1),
            "viability_pct": float(viability_arr[-1]),
            "cit_used_eq_hr": round(cit_used_eq_hr, 2),
            "max_cit_hr": max_cit_hr,
            "cit_exceeded": cit_exceeded,
            "cit_remaining_hr": cit_remaining_hr,
            "effective_safe_hr": effective_safe_hr,
            "cold_shock_warning": cold_shock_detected,
            "heat_breakdown": breakdown["heat_breakdown"],
            "advisor": breakdown["advisor"],
            "zones": {
                "t_top_zone": np.round(t_top_z_arr[plot_idx], 2).tolist(),
                "t_side_zone": np.round(t_side_z_arr[plot_idx], 2).tolist(),
                "t_bot_zone": np.round(t_bot_z_arr[plot_idx], 2).tolist(),
                "t_surf_top": np.round(t_surf_top_arr[plot_idx], 2).tolist(),
                "t_surf_side": np.round(t_surf_side_arr[plot_idx], 2).tolist(),
                "t_surf_bot": np.round(t_surf_bot_arr[plot_idx], 2).tolist(),
                "zone_end_temps": end_zones,
                "hottest_zone": hottest_zone,
                "most_stable_zone": most_stable_zone,
                "max_spatial_delta_c": max_spatial_delta_c,
            },
            "pcm_telemetry": {
                "melt_frac_curve": np.round(pcm_melt_frac[plot_idx] * 100.0, 1).tolist(),
                "phase_state_end": self.pcm_model.phase_label(float(pcm_melt_frac[-1])),
                "latent_absorbed_kj": round(float(pcm_latent_kj_arr[-1]), 2),
                "sensible_absorbed_kj": round(float(pcm_sensible_kj_arr[-1]), 2),
                "latent_curve_kj": np.round(pcm_latent_kj_arr[plot_idx], 2).tolist(),
                "sensible_curve_kj": np.round(pcm_sensible_kj_arr[plot_idx], 2).tolist(),
            },
            "energy_balance": {
                "delta_u_payload_kj": round(float(delta_u_payload_kj), 2),
                "delta_u_walls_kj": round(float(delta_u_walls_kj), 2),
                "delta_u_pcm_kj": round(float(delta_u_pcm_kj), 2),
                "delta_u_total_kj": round(float(delta_u_total_kj), 2),
                "q_net_system_kj": round(float(q_net_system_kj), 2),
                "closure_error_kj": round(float(closure_error_kj), 4),
                "closure_error_pct": round(float(closure_error_pct), 3),
                "q_walls_curve_w": np.round(q_walls_arr[plot_idx], 2).tolist(),
                "q_gasket_curve_w": np.round(q_gasket_arr[plot_idx], 2).tolist(),
                "q_pcm_curve_w": np.round(q_pcm_arr[plot_idx], 2).tolist(),
            },
            "ai_forecast": {
                "lead_min": ai_forecast["lead_min"],
                "t_pred_20m": np.array(ai_forecast["t_pred_20m"])[plot_idx].tolist(),
                "mae_c": ai_forecast["mae_c"],
                "rmse_c": ai_forecast["rmse_c"],
                "r2": ai_forecast["r2"],
                "max_error_c": ai_forecast["max_error_c"],
                "early_warning_hr": ai_forecast["early_warning_hr"],
                "early_warning_msg": ai_forecast["early_warning_msg"],
                "anomalies": ai_forecast["anomalies"],
            },
            "iot": {
                "slope_c_per_hr": ai_forecast["slope_c_per_hr"],
                "predicted_hours_to_breach": ai_forecast["predicted_hours_to_breach"],
                "sensor_noise_std_c": 0.12,
                "ai_rmse_c": ai_forecast["rmse_c"],
            },
            "peltier": {
                "enabled": self.peltier_model.enabled,
                "battery_end_pct": float(battery_pct_arr[-1]),
                "energy_removed_kj": round(cum_peltier_j / 1000.0, 2),
            },
            "heatmap_frames": heatmap_frames,
        }

    def _build_heat_breakdown_and_advisor(self, cum_wall_j, cum_gasket_j, cum_lid_j,
                                          cum_metabolic_j, cum_pcm_j, cum_peltier_j,
                                          cum_solar_j, cum_ground_j,
                                          safe_hold_hr, duration_hr, breach_type, cold_shock):
        tot_in = max(1.0, cum_wall_j + cum_gasket_j + cum_lid_j + cum_metabolic_j)
        wall_pct = round(cum_wall_j / tot_in * 100.0, 1)
        gasket_pct = round(cum_gasket_j / tot_in * 100.0, 1)
        lid_pct = round(cum_lid_j / tot_in * 100.0, 1)
        met_pct = round(cum_metabolic_j / tot_in * 100.0, 1)

        recs = []
        if cold_shock:
            recs.append("⚠️ خطر صدمة التجميد: درجة حرارة الـ PCM أقل من الحد الأدنى بدون عازل فاصل كافٍ؛ أضف Foam Spacer.")
        if gasket_pct > 28.0:
            recs.append(f"• {gasket_pct}% من الحرارة تسرب عبر الجسر الحراري للغطاء؛ تحسين إحكام الـ Gasket سيزيد مدة الأمان بقوة.")
        if wall_pct > 55.0 and self.container.material != "Vacuum Insulated Panel (VIP)":
            recs.append(f"• {wall_pct}% من الحرارة عبر الجدران؛ الترقية لـ VIP أو نظام هجين (EPS + VIP) سيقلل التسرب 3–4 مرات.")
        if cum_solar_j > 0.3 * tot_in and self.container.outer_absorptivity > 0.25:
            recs.append("• الإشعاع الشمسي يرفع حرارة السطح الخارجي؛ استخدام طلاء أبيض عاكس (α=0.15) يوفر طاقة حرارية مجانية.")
        if cum_ground_j > 0.25 * tot_in:
            recs.append("• ملامسة القاع للأرضية الساخنة تسرّع التسخين؛ إضافة أرجل مطاطية أو لوح عزل سفلي يوقف التوصيل المباشر.")
        if lid_pct > 10.0:
            recs.append(f"• فتح الغطاء تسبب في {lid_pct}% من الحمل الحراري؛ قلل زمن الفحص عند نقاط التفتيش.")
        if not self.pcm_model.enabled and safe_hold_hr < duration_hr:
            recs.append("• تفعيل عبوات الـ PCM عند 4.5°C سيمتص الحرارة الكامنة ويحافظ على ثبات درجة حرارة العضو.")
        if not recs:
            recs.append("✓ التصميم متوازن ويحقق حماية حرارية مستقرة ضمن النطاق الآمن.")

        primary_cause = max(
            [("جدران العزل", wall_pct), ("الجسر الحراري للغطاء", gasket_pct), ("فتح الغطاء", lid_pct)],
            key=lambda x: x[1]
        )[0]

        return {
            "heat_breakdown": {
                "wall_kj": round(cum_wall_j / 1000.0, 2),
                "gasket_kj": round(cum_gasket_j / 1000.0, 2),
                "lid_kj": round(cum_lid_j / 1000.0, 2),
                "metabolic_kj": round(cum_metabolic_j / 1000.0, 2),
                "pcm_absorbed_kj": round(cum_pcm_j / 1000.0, 2),
                "peltier_removed_kj": round(cum_peltier_j / 1000.0, 2),
                "solar_load_kj": round(cum_solar_j / 1000.0, 2),
                "ground_load_kj": round(cum_ground_j / 1000.0, 2),
                "wall_pct": wall_pct,
                "gasket_pct": gasket_pct,
                "lid_pct": lid_pct,
                "metabolic_pct": met_pct,
            },
            "advisor": {
                "primary_cause": primary_cause,
                "status": breach_type,
                "recommendations": recs,
            },
        }


# ==============================================================================
# 6. DESIGN OPTIMIZER & ROUTE RISK PLANNER
# ==============================================================================

class DesignOptimizer:
    """مقارنة التصميمات (A/B/C) + البحث متعدد الطبقات + تحليل مخاطر الرحلات."""
    def __init__(self, organ_name, transport_model: TransportModel, base_container: Container,
                 base_pcm: PCMModel, base_peltier: PeltierModel = None):
        self.organ_name = organ_name
        self.transport_model = transport_model
        self.base_container = base_container
        self.base_pcm = base_pcm
        self.base_peltier = base_peltier or PeltierModel(enabled=False)

    def evaluate_designs(self, duration_hours=8.0, t_init_c=4.0, ambient_const_c=30.0,
                         use_transport=True, h_out=12.0, w_stability=0.55, w_weight=0.25, w_cost=0.20):
        c_a = Container("Design A (1-Layer)", self.base_container.length_cm, self.base_container.width_cm,
                        self.base_container.height_cm, self.base_container.material, self.base_container.thickness_cm,
                        1, coating=self.base_container.coating, gasket_bridge_w_k=self.base_container.gasket_bridge_w_k)
        p_a = PCMModel(enabled=False)

        c_b = Container("Design B (2-Layer Hybrid)", self.base_container.length_cm, self.base_container.width_cm,
                        self.base_container.height_cm,
                        layers=[
                            {"material": self.base_container.material, "thickness_cm": self.base_container.thickness_cm},
                            {"material": "Vacuum Insulated Panel (VIP)", "thickness_cm": min(2.5, self.base_container.thickness_cm)},
                        ],
                        coating=self.base_container.coating, gasket_bridge_w_k=self.base_container.gasket_bridge_w_k)
        p_b = PCMModel(enabled=False)

        c_c = Container("Design C (Hybrid + PCM)", self.base_container.length_cm, self.base_container.width_cm,
                        self.base_container.height_cm,
                        layers=c_b.layers_spec,
                        coating="White Reflective (أبيض عاكس)", gasket_bridge_w_k=self.base_container.gasket_bridge_w_k * 0.7)
        p_c = PCMModel(
            enabled=True,
            mass_kg=self.base_pcm.mass_kg,
            t_melt_c=self.base_pcm.t_melt_c,
            latent_heat_kj_kg=self.base_pcm.latent_heat_kj_kg,
            specific_heat_kj_kgk=self.base_pcm.specific_heat_kj_kgk,
            buffer_r_kw=self.base_pcm.buffer_r_kw,
        )

        results = []
        t_mod = self.transport_model if use_transport else None
        mode_props = self.transport_model.mode_props()
        for cont, pcm in [(c_a, p_a), (c_b, p_b), (c_c, p_c)]:
            tm = ThermalModel(cont, h_in=mode_props["h_in"], h_out=h_out * mode_props["h_out_mult"],
                              solar_wm2=self.transport_model.solar_irradiance_wm2,
                              ground_contact=self.transport_model.ground_contact)
            eb = EnergyBalance(cont, tm, pcm, organ_name=self.organ_name)
            sim = eb.run(duration_hours=duration_hours, t_init_c=t_init_c,
                         ambient_const_c=ambient_const_c, transport_model=t_mod,
                         dt_seconds=90.0, compute_heatmaps=False)
            mass = round(cont.total_mass_kg(pcm.mass_kg if pcm.enabled else 0.0), 2)
            cost = round(cont.estimated_cost_usd(pcm.enabled, pcm.mass_kg), 2)
            results.append({
                "name": cont.name,
                "times_hr": sim["times_hr"],
                "t_box": sim["t_box"],
                "safe_min": sim["safe_min"],
                "safe_max": sim["safe_max"],
                "in_safe_pct": sim["in_safe_pct"],
                "viability_pct": sim["viability_pct"],
                "mass_kg": mass,
                "cost_usd": cost,
                "safe_hold_hr": sim["safe_hold_hr"],
                "total_heat_kj": sim["total_heat_kj"],
                "final_temp_c": sim["final_temp_c"],
            })

        max_hold = max(r["safe_hold_hr"] for r in results) or 1.0
        min_mass = min(r["mass_kg"] for r in results) or 1.0
        min_cost = min(r["cost_usd"] for r in results) or 1.0
        w_sum = max(1e-6, w_stability + w_weight + w_cost)
        ws, ww, wc = w_stability / w_sum, w_weight / w_sum, w_cost / w_sum
        for r in results:
            stab_norm = (r["safe_hold_hr"] / max_hold) * 0.65 + (r["in_safe_pct"] / 100.0) * 0.20 + (r["viability_pct"] / 100.0) * 0.15
            r["score"] = round((ws * stab_norm + ww * (min_mass / r["mass_kg"]) + wc * (min_cost / r["cost_usd"])) * 100.0, 1)
        best = max(results, key=lambda x: x["score"])
        return results, best

    def auto_optimize(self, duration_hours=8.0, t_init_c=4.0, ambient_const_c=35.0,
                      use_transport=True, h_out=12.0, max_weight_kg=None, max_budget_usd=None):
        """بحث آلي متعدد الطبقات عبر المواد والسمك وكتلة الـ PCM."""
        candidates = []
        layer_configs = [
            ("PU 4cm", [{"material": "Polyurethane Foam (PU)", "thickness_cm": 4.0}]),
            ("PU 6cm", [{"material": "Polyurethane Foam (PU)", "thickness_cm": 6.0}]),
            ("EPS 5cm", [{"material": "Expanded Polystyrene (EPS)", "thickness_cm": 5.0}]),
            ("VIP 2.5cm", [{"material": "Vacuum Insulated Panel (VIP)", "thickness_cm": 2.5}]),
            ("Aerogel 2.5cm", [{"material": "Silica Aerogel Blanket", "thickness_cm": 2.5}]),
            ("Hybrid EPS+VIP", [
                {"material": "Expanded Polystyrene (EPS)", "thickness_cm": 2.5},
                {"material": "Vacuum Insulated Panel (VIP)", "thickness_cm": 2.0},
            ]),
            ("Hybrid PU+Aerogel", [
                {"material": "Polyurethane Foam (PU)", "thickness_cm": 2.5},
                {"material": "Silica Aerogel Blanket", "thickness_cm": 2.0},
            ]),
            ("3-Layer PU+VIP+Aerogel", [
                {"material": "Polyurethane Foam (PU)", "thickness_cm": 2.0},
                {"material": "Vacuum Insulated Panel (VIP)", "thickness_cm": 1.5},
                {"material": "Silica Aerogel Blanket", "thickness_cm": 1.0},
            ]),
        ]
        pcm_masses = [0.0, 1.0, 2.0, 3.0]
        t_mod = self.transport_model if use_transport else None
        mode_props = self.transport_model.mode_props()

        for label, l_spec in layer_configs:
            for pm in pcm_masses:
                cont = Container(
                    name=f"{label} + {pm:.0f}kg PCM" if pm > 0 else label,
                    length_cm=self.base_container.length_cm,
                    width_cm=self.base_container.width_cm,
                    height_cm=self.base_container.height_cm,
                    layers=l_spec,
                    coating="White Reflective (أبيض عاكس)",
                    gasket_bridge_w_k=0.032,
                )
                vol_check = cont.check_volume_fit(self.organ_name, pm > 0, pm)
                if not vol_check["fits"]:
                    continue

                mass = round(cont.total_mass_kg(pm), 2)
                cost = round(cont.estimated_cost_usd(pm > 0, pm), 2)
                if max_weight_kg is not None and mass > max_weight_kg:
                    continue
                if max_budget_usd is not None and cost > max_budget_usd:
                    continue

                pcm = PCMModel(enabled=(pm > 0), mass_kg=max(0.1, pm), t_melt_c=self.base_pcm.t_melt_c,
                               latent_heat_kj_kg=self.base_pcm.latent_heat_kj_kg)
                tm = ThermalModel(cont, h_in=mode_props["h_in"], h_out=h_out * mode_props["h_out_mult"],
                                  solar_wm2=self.transport_model.solar_irradiance_wm2,
                                  ground_contact=self.transport_model.ground_contact)
                eb = EnergyBalance(cont, tm, pcm, organ_name=self.organ_name)
                sim = eb.run(duration_hours=duration_hours, t_init_c=t_init_c,
                             ambient_const_c=ambient_const_c, transport_model=t_mod,
                             dt_seconds=75.0, compute_heatmaps=False)

                candidates.append({
                    "name": cont.name,
                    "layers": l_spec,
                    "pcm_mass_kg": pm,
                    "safe_hold_hr": sim["safe_hold_hr"],
                    "viability_pct": sim["viability_pct"],
                    "in_safe_pct": sim["in_safe_pct"],
                    "final_temp_c": sim["final_temp_c"],
                    "mass_kg": mass,
                    "cost_usd": cost,
                    "r_tot": round(cont.total_thermal_resistance(mode_props["h_in"], h_out), 3),
                    "meets_target": sim["safe_hold_hr"] >= duration_hours,
                })

        if not candidates:
            return []

        max_hold = max(c["safe_hold_hr"] for c in candidates) or 1.0
        min_mass = min(c["mass_kg"] for c in candidates) or 1.0
        min_cost = min(c["cost_usd"] for c in candidates) or 1.0
        for c in candidates:
            c["score"] = round((
                0.60 * (c["safe_hold_hr"] / max_hold)
                + 0.20 * (min_mass / c["mass_kg"])
                + 0.20 * (min_cost / c["cost_usd"])
            ) * 100.0, 1)
        candidates.sort(key=lambda x: (x["meets_target"], x["score"]), reverse=True)
        return candidates[:8]


def analyze_route_risks(organ, proto, container, pcm, peltier, t_init_c, base_duration_hr=8.0, h_out=12.0):
    """تحليل مخاطر المسارات (Route Risk Analysis) عبر 5 سيناريوهات نقل مختلفة."""
    profiles = [
        {"name": "Mild Air Cargo", "scenario": "Mild Air Transit (18→24→26→20°C)", "mode": "air_cargo", "solar": 100.0, "delay": 0.0, "ground": False},
        {"name": "Standard Urban Ambulance", "scenario": "Standard Trip (20→30→35→25°C)", "mode": "ambulance", "solar": 300.0, "delay": 0.0, "ground": True},
        {"name": "Cold Climate Transit", "scenario": "Cold Climate (8→14→16→10°C)", "mode": "ambulance", "solar": 120.0, "delay": 0.0, "ground": False},
        {"name": "Desert Heatwave Express", "scenario": "Desert Heatwave (28→38→44→34°C)", "mode": "ambulance", "solar": 750.0, "delay": 0.0, "ground": True},
        {"name": "Heatwave + 2h Stoppage Delay", "scenario": "Desert Heatwave (28→38→44→34°C)", "mode": "multimodal", "solar": 850.0, "delay": 2.0, "ground": True},
    ]

    risks = []
    for p in profiles:
        wp = TRANSPORT_SCENARIOS[p["scenario"]]
        tm_trans = TransportModel(
            waypoints=wp, delay_hours=p["delay"], solar_irradiance_wm2=p["solar"],
            transport_mode=p["mode"], ground_contact=p["ground"]
        )
        dur = max(base_duration_hr, tm_trans.total_duration_hours())
        m_props = tm_trans.mode_props()
        tm = ThermalModel(container, h_in=m_props["h_in"], h_out=h_out * m_props["h_out_mult"],
                          solar_wm2=p["solar"], ground_contact=p["ground"])
        eb = EnergyBalance(container, tm, pcm, organ_name=organ, peltier_model=peltier)
        sim = eb.run(duration_hours=dur, t_init_c=t_init_c, transport_model=tm_trans,
                     dt_seconds=60.0, compute_heatmaps=False)

        margin_hr = round(sim["safe_hold_hr"] - dur, 2)
        risk_score = round(min(100.0, max(0.0, (1.0 - sim["safe_hold_hr"] / dur) * 65.0 + (100.0 - sim["viability_pct"]) * 0.45)), 1)
        if margin_hr >= 0.0 and sim["viability_pct"] >= 85.0:
            level = "LOW"
        elif margin_hr >= -0.5 and sim["viability_pct"] >= 70.0:
            level = "MODERATE"
        elif sim["viability_pct"] >= 50.0:
            level = "HIGH"
        else:
            level = "CRITICAL"

        risks.append({
            "route_name": p["name"],
            "mode": m_props["label"],
            "duration_hr": round(dur, 2),
            "safe_hold_hr": sim["safe_hold_hr"],
            "safety_margin_hr": margin_hr,
            "max_temp_c": sim["max_temp_c"],
            "min_temp_c": sim["min_temp_c"],
            "viability_pct": sim["viability_pct"],
            "pcm_melt_end_pct": sim["pcm_melt_end_pct"],
            "failure_mode": sim["breach_type"],
            "risk_score": risk_score,
            "risk_level": level,
        })

    risks.sort(key=lambda x: x["risk_score"])
    return risks


# ==============================================================================
# 7. SUSTAINABILITY & HELPER BUILDERS
# ==============================================================================

def build_models_from_payload(payload):
    organ = payload.get("organ", "Heart (القلب)")
    if organ not in ORGAN_PROTOCOLS:
        organ = "Heart (القلب)"
    proto = ORGAN_PROTOCOLS[organ]

    layers = payload.get("layers")
    coating = payload.get("coating", "Standard Medical (طبي قياسي)")
    gasket_w_k = to_float(payload.get("gasket_bridge_w_k"), "gasket_bridge_w_k", 0.005, 0.5, 0.045)
    outer_abs = payload.get("outer_absorptivity")
    if outer_abs is not None and outer_abs != "":
        outer_abs = to_float(outer_abs, "outer_absorptivity", 0.05, 0.98)
    else:
        outer_abs = None

    c = Container(
        name=f"Design ({payload.get('num_layers', 1)}L)",
        length_cm=to_float(payload.get("length_cm"), "length_cm", 12.0, 120.0, 32.0),
        width_cm=to_float(payload.get("width_cm"), "width_cm", 12.0, 120.0, 26.0),
        height_cm=to_float(payload.get("height_cm"), "height_cm", 12.0, 120.0, 26.0),
        material=payload.get("material", "Polyurethane Foam (PU)"),
        thickness_cm=to_float(payload.get("thickness_cm"), "thickness_cm", 0.5, 20.0, 4.0),
        num_layers=to_int(payload.get("num_layers"), "num_layers", 1, 3, 1),
        layers=layers,
        coating=coating,
        gasket_bridge_w_k=gasket_w_k,
        outer_absorptivity=outer_abs,
    )

    pcm_preset = payload.get("pcm_preset", "Custom PCM")
    preset_vals = PCM_PRESETS.get(pcm_preset, PCM_PRESETS["Custom PCM"])
    pcm_init_raw = payload.get("pcm_init_temp_c")
    pcm_init_c = to_float(pcm_init_raw, "pcm_init_temp_c", -30.0, 25.0) if (pcm_init_raw is not None and pcm_init_raw != "") else None

    pcm = PCMModel(
        enabled=bool(payload.get("pcm_enabled", True)),
        mass_kg=to_float(payload.get("pcm_mass"), "pcm_mass", 0.1, 15.0, 1.5),
        t_melt_c=to_float(payload.get("pcm_tmelt"), "pcm_tmelt", -10.0, 20.0, preset_vals["t_melt_c"]),
        latent_heat_kj_kg=to_float(payload.get("pcm_latent"), "pcm_latent", 10.0, 400.0, preset_vals["latent_heat_kj_kg"]),
        specific_heat_kj_kgk=preset_vals["specific_heat_kj_kgk"],
        preset=pcm_preset,
        init_temp_c=pcm_init_c,
        buffer_r_kw=to_float(payload.get("pcm_buffer_r_kw"), "pcm_buffer_r_kw", 0.0, 0.5, 0.06),
        density_kg_m3=preset_vals["density_kg_m3"],
    )

    peltier = PeltierModel(
        enabled=bool(payload.get("peltier_enabled", False)),
        max_cooling_w=to_float(payload.get("peltier_watts"), "peltier_watts", 2.0, 80.0, 18.0),
        set_point_c=to_float(payload.get("peltier_setpoint_c"), "peltier_setpoint_c", 2.0, 10.0, 5.5),
        cop=to_float(payload.get("peltier_cop"), "peltier_cop", 0.2, 1.2, 0.55),
        battery_wh=to_float(payload.get("peltier_battery_wh"), "peltier_battery_wh", 20.0, 1000.0, 140.0),
    )

    custom_wp = payload.get("custom_waypoints")
    scenario = payload.get("scenario", "Standard Trip (20→30→35→25°C)")
    if custom_wp and isinstance(custom_wp, list) and len(custom_wp) >= 2:
        waypoints = [(to_float(p[0], "wp_time", 0.0, 72.0), to_float(p[1], "wp_temp", -40.0, 65.0)) for p in custom_wp]
    else:
        waypoints = TRANSPORT_SCENARIOS.get(scenario, TRANSPORT_SCENARIOS["Standard Trip (20→30→35→25°C)"])

    delay_hr = to_float(payload.get("delay_hr"), "delay_hr", 0.0, 24.0, 0.0)
    solar_wm2 = to_float(payload.get("solar_wm2"), "solar_wm2", 0.0, 1500.0, 250.0)
    h_out = to_float(payload.get("h_out"), "h_out", 1.0, 100.0, 12.0)
    use_transport = bool(payload.get("use_transport", True))
    const_amb = to_float(payload.get("const_amb"), "const_amb", -30.0, 60.0, 32.0)
    dur_input = to_float(payload.get("duration_hr"), "duration_hr", 1.0, 48.0, 8.0)

    transport = TransportModel(
        waypoints=waypoints,
        delay_hours=delay_hr,
        solar_irradiance_wm2=solar_wm2,
        transport_mode=payload.get("transport_mode", "stationary"),
        ground_contact=bool(payload.get("ground_contact", True)),
        ground_delta_c=to_float(payload.get("ground_delta_c"), "ground_delta_c", 0.0, 35.0, 10.0),
        lid_openings=payload.get("lid_openings", []),
    )
    dur = max(dur_input, transport.total_duration_hours()) if use_transport else dur_input
    return organ, proto, c, pcm, peltier, transport, scenario, use_transport, const_amb, h_out, dur


def compute_sustainability(container: Container, pcm: PCMModel, peltier: PeltierModel, num_trips=50):
    reusable_capex = container.estimated_cost_usd(pcm.enabled, pcm.mass_kg, peltier.cost_usd)
    reusable_per_trip = round((reusable_capex / max(1, num_trips)) + 3.5, 2)
    single_use_per_trip = 38.0
    total_reusable = reusable_capex + num_trips * 3.5
    total_single_use = num_trips * single_use_per_trip
    savings_usd = round(total_single_use - total_reusable, 2)
    waste_saved_kg = round((num_trips - 1) * 1.35, 1)
    co2_saved_kg = round(waste_saved_kg * 3.2 - container.insulation_co2_kg(), 1)
    return {
        "num_trips": num_trips,
        "reusable_capex_usd": round(reusable_capex, 2),
        "reusable_cost_per_trip_usd": reusable_per_trip,
        "single_use_cost_per_trip_usd": single_use_per_trip,
        "total_savings_usd": savings_usd,
        "waste_saved_kg": max(0.0, waste_saved_kg),
        "co2_saved_kg": max(0.0, co2_saved_kg),
    }


def run_full_backend(payload, save_history=True):
    organ, proto, c, pcm, peltier, transport, scenario, use_transport, const_amb, h_out, dur = build_models_from_payload(payload)
    mode_props = transport.mode_props()
    h_in_eff = mode_props["h_in"]
    h_out_eff = h_out * mode_props["h_out_mult"]

    tm = ThermalModel(c, h_in=h_in_eff, h_out=h_out_eff, solar_wm2=transport.solar_irradiance_wm2,
                      ground_contact=transport.ground_contact)
    eb = EnergyBalance(c, tm, pcm, organ_name=organ, peltier_model=peltier)
    t_init_c = to_float(payload.get("t_init_c"), "t_init_c", -5.0, 20.0, proto["ideal_init"])

    sim = eb.run(
        duration_hours=dur,
        t_init_c=t_init_c,
        ambient_const_c=const_amb,
        transport_model=transport if use_transport else None,
        dt_seconds=30.0,
        compute_heatmaps=True,
    )

    # PCM Counterfactual (With PCM vs Without PCM)
    pcm_comparison = None
    if pcm.enabled:
        eb_nopcm = EnergyBalance(c, tm, PCMModel(enabled=False), organ_name=organ, peltier_model=peltier)
        sim_nopcm = eb_nopcm.run(
            duration_hours=dur, t_init_c=t_init_c, ambient_const_c=const_amb,
            transport_model=transport if use_transport else None,
            dt_seconds=60.0, compute_heatmaps=False
        )
        pcm_comparison = {
            "hold_with_pcm_hr": sim["safe_hold_hr"],
            "hold_without_pcm_hr": sim_nopcm["safe_hold_hr"],
            "hold_gain_hr": round(sim["safe_hold_hr"] - sim_nopcm["safe_hold_hr"], 2),
            "final_temp_with_pcm_c": sim["final_temp_c"],
            "final_temp_without_pcm_c": sim_nopcm["final_temp_c"],
            "viability_gain_pct": round(sim["viability_pct"] - sim_nopcm["viability_pct"], 1),
            "times_hr_baseline": sim_nopcm["times_hr"],
            "t_box_without_pcm": sim_nopcm["t_box"],
        }

    crit = payload.get("criteria", "balanced")
    if crit == "safety":
        ws, ww, wc = 0.80, 0.10, 0.10
    elif crit == "budget":
        ws, ww, wc = 0.30, 0.35, 0.35
    else:
        ws, ww, wc = 0.55, 0.25, 0.20

    opt = DesignOptimizer(organ, transport, c, pcm, peltier)
    comp_results, best = opt.evaluate_designs(
        duration_hours=dur, t_init_c=t_init_c, ambient_const_c=const_amb,
        use_transport=use_transport, h_out=h_out, w_stability=ws, w_weight=ww, w_cost=wc
    )

    r_tot = round(c.total_thermal_resistance(h_in=h_in_eff, h_out=h_out_eff), 3)
    u_val = round(c.overall_u_value(h_in=h_in_eff, h_out=h_out_eff), 3)
    mass = round(c.total_mass_kg(pcm.mass_kg if pcm.enabled else 0.0, peltier.battery_mass_kg), 2)
    cost = round(c.estimated_cost_usd(pcm.enabled, pcm.mass_kg, peltier.cost_usd), 2)
    pcm_cap = round(pcm.total_latent_capacity_kj(), 1)
    vol_check = c.check_volume_fit(organ, pcm.enabled, pcm.mass_kg, pcm.density_kg_m3)
    sustainability = compute_sustainability(c, pcm, peltier, num_trips=to_int(payload.get("num_trips"), "num_trips", 1, 500, 50))
    include_routes = bool(payload.get("include_route_risks", False))
    route_risks = analyze_route_risks(organ, proto, c, pcm, peltier, t_init_c, base_duration_hr=dur, h_out=h_out) if include_routes else []

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    layers_desc = " + ".join(f"{l['material']} ({l['thickness_cm']:.1f}cm)" for l in c.layers_spec)
    eb_sum = sim["energy_balance"]
    ai_sum = sim["ai_forecast"]
    zn_sum = sim["zones"]

    report_lines = [
        "========================================================================",
        "               OrganSafe+ 2.0 ENGINEERING SIMULATION REPORT             ",
        "========================================================================",
        f"Generated On : {now_str}",
        "Disclaimer   : Educational Biomedical Engineering Simulation Only.",
        "               Not a Certified Medical Device.",
        "",
        "1. ORGAN & BIOLOGICAL VIABILITY PROTOCOL",
        "------------------------------------------------------------------------",
        f"  Organ Selected     : {organ}",
        f"  Protocol Notes     : {proto['notes']}",
        f"  Safe Temp Window   : {proto['target_min']:.1f} °C  to  {proto['target_max']:.1f} °C",
        f"  Estimated Viability: {sim['viability_pct']:.1f}%  (Eq. CIT Used: {sim['cit_used_eq_hr']:.2f}h / {sim['max_cit_hr']:.1f}h)",
        "",
        "2. CONTAINER GEOMETRY, HYBRID LAYERS & VOLUME CHECK",
        "------------------------------------------------------------------------",
        f"  Inner Dimensions   : {c.length_cm:.1f} × {c.width_cm:.1f} × {c.height_cm:.1f} cm ({c.inner_volume_liters():.2f} L)",
        f"  Wall Layers        : {layers_desc}",
        f"  Coating & Seal     : {c.coating} (α={c.outer_absorptivity:.2f}) | Gasket={c.gasket_bridge_w_k:.3f} W/K",
        f"  Thermal Resistance : {r_tot:.3f} K/W  (U-Value = {u_val:.3f} W/m²·K)",
        f"  Volume Fit Status  : {'OK' if vol_check['fits'] else 'WARNING - TOO SMALL'} (Remaining: {vol_check['remaining_l']} L)",
        f"  Total Mass & Cost  : {mass:.2f} kg  |  ${cost:.2f}",
        "",
        "3. PCM PHASE CHANGE & BASELINE COMPARISON",
        "------------------------------------------------------------------------",
        f"  PCM Status         : {'ENABLED (' + pcm.preset + ')' if pcm.enabled else 'DISABLED'}",
        f"  PCM Specifications : {pcm.mass_kg:.2f} kg | T_melt = {pcm.t_melt_c:.1f}°C | Latent Cap = {pcm_cap:.1f} kJ",
        f"  PCM Phase at End   : {sim['pcm_telemetry']['phase_state_end']} (Melt: {sim['pcm_melt_end_pct']:.1f}%)",
        f"  Latent / Sensible  : {sim['pcm_telemetry']['latent_absorbed_kj']:.2f} kJ Latent | {sim['pcm_telemetry']['sensible_absorbed_kj']:.2f} kJ Sensible",
    ]
    if pcm_comparison:
        report_lines.append(
            f"  PCM Hold Gain      : +{pcm_comparison['hold_gain_hr']:.2f}h ({pcm_comparison['hold_without_pcm_hr']:.2f}h → {pcm_comparison['hold_with_pcm_hr']:.2f}h)"
        )
    report_lines.extend([
        f"  Peltier Backup     : {'ENABLED (' + str(peltier.max_cooling_w) + 'W)' if peltier.enabled else 'DISABLED'}",
        "",
        "4. THERMODYNAMIC ENERGY BALANCE (ΔU = Q_in - Q_out)",
        "------------------------------------------------------------------------",
        f"  ΔU Payload         : {eb_sum['delta_u_payload_kj']:+.2f} kJ",
        f"  ΔU Walls           : {eb_sum['delta_u_walls_kj']:+.2f} kJ",
        f"  ΔU PCM             : {eb_sum['delta_u_pcm_kj']:+.2f} kJ",
        f"  ΔU Total vs Q_net  : {eb_sum['delta_u_total_kj']:+.2f} kJ vs {eb_sum['q_net_system_kj']:+.2f} kJ (Error: {eb_sum['closure_error_pct']:.3f}%)",
        f"  Heat Gain Breakdown: Walls {sim['heat_breakdown']['wall_pct']}% | Gasket {sim['heat_breakdown']['gasket_pct']}% | Lid {sim['heat_breakdown']['lid_pct']}%",
        "",
        "5. SPATIAL THERMAL STRESS & AI PREDICTIVE VALIDATION (+20 min)",
        "------------------------------------------------------------------------",
        f"  Final Core Temp    : {sim['final_temp_c']:.2f} °C  (Min: {sim['min_temp_c']:.2f}°C | Max: {sim['max_temp_c']:.2f}°C)",
        f"  Safe Hold Time     : {sim['safe_hold_hr']:.2f} hours ({sim['in_safe_pct']:.1f}% inside band) | {sim['breach_type']}",
        f"  Hottest / Stable   : {zn_sum['hottest_zone']} | {zn_sum['most_stable_zone']} (ΔT_spatial = {zn_sum['max_spatial_delta_c']:.2f}°C)",
        f"  AI Forecast Metrics: MAE={ai_sum['mae_c']:.3f}°C | RMSE={ai_sum['rmse_c']:.3f}°C | R²={ai_sum['r2']:.4f}",
        f"  AI Early Warning   : {ai_sum['early_warning_msg']}",
        "",
        "6. ENGINEERING ADVISOR & ROUTE RISK MATRIX",
        "------------------------------------------------------------------------",
    ])
    for rec in sim["advisor"]["recommendations"]:
        report_lines.append(f"  {rec}")
    report_lines.append("")
    for rk in route_risks:
        report_lines.append(
            f"  • {rk['route_name']:28s} | {rk['risk_level']:8s} ({rk['risk_score']:4.1f}) | Hold: {rk['safe_hold_hr']:5.2f}h / {rk['duration_hr']:5.2f}h"
        )

    report_lines.extend([
        "",
        "7. DESIGN COMPARISON & SUSTAINABILITY",
        "------------------------------------------------------------------------",
    ])
    for item in comp_results:
        report_lines.append(
            f"  • {item['name']:24s} | Hold: {item['safe_hold_hr']:5.2f}h | "
            f"Viability: {item['viability_pct']:5.1f}% | Mass: {item['mass_kg']:5.2f}kg | "
            f"Cost: ${item['cost_usd']:6.2f} | Score: {item['score']:5.1f}"
        )
    report_lines.append(f"\n  ★ RECOMMENDED DESIGN: {best['name']} (Score {best['score']:.1f}/100)")
    report_lines.append(f"  ♻ Sustainability ({sustainability['num_trips']} trips): ${sustainability['reusable_cost_per_trip_usd']}/trip | Waste Saved: {sustainability['waste_saved_kg']} kg")

    result = {
        "organ": organ,
        "organ_shape": proto["shape"],
        "protocol_notes": proto["notes"],
        "organ_profile": {
            "mass_kg": proto["mass_kg"],
            "cp_j_kgk": proto["cp_j_kgk"],
            "solution_vol_l": proto["solution_vol_l"],
            "metabolic_w": proto["metabolic_w"],
            "q10": proto["q10"],
            "max_cit_hr": proto["max_cit_hr"],
            "target_min": proto["target_min"],
            "target_max": proto["target_max"],
            "medium": "Optisol-GS / Cornisol" if proto["shape"] == "cornea" else ("UW / HTK / Celsior" if proto["shape"] == "heart" else "UW / HTK"),
        },
        "container": {
            "length_cm": c.length_cm, "width_cm": c.width_cm, "height_cm": c.height_cm,
            "thickness_cm": c.thickness_cm, "num_layers": c.num_layers,
            "material": c.material, "layers": c.layers_spec, "layer_details": c.get_layer_breakdown(),
            "coating": c.coating, "outer_absorptivity": c.outer_absorptivity,
            "gasket_bridge_w_k": c.gasket_bridge_w_k, "r_tot": r_tot, "u_val": u_val,
            "volume_l": round(c.inner_volume_liters(), 2),
            "mass_kg": mass, "cost_usd": cost,
            "volume_check": vol_check,
        },
        "pcm": {
            "enabled": pcm.enabled, "preset": pcm.preset, "mass_kg": pcm.mass_kg,
            "t_melt_c": pcm.t_melt_c, "capacity_kj": pcm_cap,
            "buffer_r_kw": pcm.buffer_r_kw, "comparison": pcm_comparison,
        },
        "peltier": {
            "enabled": peltier.enabled, "max_cooling_w": peltier.max_cooling_w,
            "battery_wh": peltier.battery_wh, "mass_kg": peltier.battery_mass_kg,
        },
        "env": {
            "solar_wm2": transport.solar_irradiance_wm2, "h_out": h_out,
            "h_in": h_in_eff, "delay_hr": transport.delay_hours,
            "transport_mode": transport.transport_mode, "ground_contact": transport.ground_contact,
        },
        "sim": sim,
        "comparison": {"results": comp_results, "best": best},
        "route_risks": route_risks,
        "sustainability": sustainability,
        "report_text": "\n".join(report_lines),
    }

    if save_history:
        try:
            result["run_id"] = save_run_to_db(payload, result)
        except Exception:
            result["run_id"] = None

    return result


# ==============================================================================
# 8. SENSITIVITY ANALYSIS, VALIDATION & LIVE WEATHER
# ==============================================================================

def run_sensitivity_analysis(payload):
    base_res = run_full_backend(payload, save_history=False)
    base_hold = base_res["sim"]["safe_hold_hr"]
    base_viab = base_res["sim"]["viability_pct"]

    params = [
        ("thickness_cm", "Wall Thickness (±20%)", 4.0),
        ("pcm_mass", "PCM Mass (±20%)", 1.5),
        ("solar_wm2", "Solar Load (±20%)", 250.0),
        ("h_out", "Wind / h_out (±20%)", 12.0),
        ("gasket_bridge_w_k", "Gasket Seal Loss (±20%)", 0.045),
    ]
    tornado = []
    for key, label, default_v in params:
        base_val = to_float(payload.get(key), key, None, None, default_v)
        if base_val <= 0:
            continue
        p_low = dict(payload)
        p_high = dict(payload)
        p_low[key] = max(0.01, base_val * 0.8)
        p_high[key] = base_val * 1.2
        if key == "thickness_cm" and "layers" in payload and isinstance(payload["layers"], list):
            p_low["layers"] = [{**l, "thickness_cm": max(0.5, l["thickness_cm"] * 0.8)} for l in payload["layers"]]
            p_high["layers"] = [{**l, "thickness_cm": l["thickness_cm"] * 1.2} for l in payload["layers"]]

        res_low = run_full_backend(p_low, save_history=False)
        res_high = run_full_backend(p_high, save_history=False)
        hold_low = res_low["sim"]["safe_hold_hr"]
        hold_high = res_high["sim"]["safe_hold_hr"]
        tornado.append({
            "parameter": key,
            "label": label,
            "base_val": round(base_val, 3),
            "hold_at_minus20": hold_low,
            "hold_at_plus20": hold_high,
            "swing_hr": round(abs(hold_high - hold_low), 2),
            "viability_at_minus20": res_low["sim"]["viability_pct"],
            "viability_at_plus20": res_high["sim"]["viability_pct"],
        })

    tornado.sort(key=lambda x: x["swing_hr"], reverse=True)
    return {"base_safe_hold_hr": base_hold, "base_viability_pct": base_viab, "tornado": tornado}


def validate_with_logger(payload):
    logger_data = payload.get("logger_points", [])
    csv_text = payload.get("csv_text", "")
    if csv_text and not logger_data:
        reader = csv.reader(io.StringIO(csv_text.strip()))
        for row in reader:
            if len(row) >= 2:
                try:
                    logger_data.append({"time_hr": float(row[0]), "temp_c": float(row[1])})
                except ValueError:
                    continue

    if len(logger_data) < 2:
        raise ValidationError("Provide at least 2 valid (time_hr, temp_c) data logger points.")

    sim_res = run_full_backend(payload, save_history=False)
    sim_t = np.array(sim_res["sim"]["times_hr"])
    sim_temp = np.array(sim_res["sim"]["t_box"])

    obs_t = np.array([float(p["time_hr"]) for p in logger_data])
    obs_temp = np.array([float(p["temp_c"]) for p in logger_data])
    pred_temp = np.interp(obs_t, sim_t, sim_temp)

    errors = obs_temp - pred_temp
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(np.abs(errors)))
    max_err = float(np.max(np.abs(errors)))
    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((obs_temp - np.mean(obs_temp)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-6 else 1.0

    return {
        "rmse_c": round(rmse, 3),
        "mae_c": round(mae, 3),
        "max_error_c": round(max_err, 3),
        "r2": round(r2, 4),
        "points_compared": len(obs_t),
        "obs_times_hr": obs_t.tolist(),
        "obs_temp_c": obs_temp.tolist(),
        "sim_interp_c": np.round(pred_temp, 2).tolist(),
    }


def fetch_live_weather_waypoints(city_name, duration_hours=8):
    if not city_name:
        raise ValidationError("City name is required.")
    q = urllib.parse.quote(city_name)
    geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={q}&count=1&language=en&format=json"
    with urllib.request.urlopen(geo_url, timeout=6) as resp:
        geo = json.loads(resp.read().decode("utf-8"))
    if not geo.get("results"):
        raise ValidationError(f"City '{city_name}' not found.")
    loc = geo["results"][0]
    lat, lon = loc["latitude"], loc["longitude"]

    wx_url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        f"&hourly=temperature_2m,shortwave_radiation&forecast_days=2"
    )
    with urllib.request.urlopen(wx_url, timeout=6) as resp:
        wx = json.loads(resp.read().decode("utf-8"))

    temps = wx["hourly"]["temperature_2m"][: max(2, int(duration_hours) + 1)]
    rads = wx["hourly"].get("shortwave_radiation", [250.0] * len(temps))[: len(temps)]
    waypoints = [[float(i), float(t)] for i, t in enumerate(temps)]
    avg_solar = round(float(np.mean(rads)), 1) if rads else 250.0
    return {
        "city": f"{loc.get('name')}, {loc.get('country', '')}".strip(", "),
        "latitude": lat,
        "longitude": lon,
        "waypoints": waypoints,
        "avg_solar_wm2": avg_solar,
    }


# ==============================================================================
# 9. FLASK ROUTES
# ==============================================================================

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/presets", methods=["GET"])
def api_presets():
    return jsonify({
        "organs": ORGAN_PROTOCOLS,
        "materials": INSULATION_MATERIALS,
        "pcm_presets": PCM_PRESETS,
        "coatings": SURFACE_COATINGS,
        "transport_modes": TRANSPORT_MODES,
        "scenarios": TRANSPORT_SCENARIOS,
    })


@app.route("/api/simulate", methods=["POST"])
def api_simulate():
    payload = request.get_json(silent=True) or {}
    save_hist = bool(payload.get("save_history", True))
    result = run_full_backend(payload, save_history=save_hist)
    return jsonify(result)


@app.route("/api/route_risk", methods=["POST"])
def api_route_risk():
    payload = request.get_json(silent=True) or {}
    organ, proto, c, pcm, peltier, _, _, _, _, h_out, dur = build_models_from_payload(payload)
    t_init_c = to_float(payload.get("t_init_c"), "t_init_c", -5.0, 20.0, proto["ideal_init"])
    risks = analyze_route_risks(organ, proto, c, pcm, peltier, t_init_c, base_duration_hr=dur, h_out=h_out)
    return jsonify({"organ": organ, "route_risks": risks})


@app.route("/api/optimize", methods=["POST"])
def api_optimize():
    payload = request.get_json(silent=True) or {}
    organ, proto, c, pcm, peltier, transport, _, use_transport, const_amb, h_out, dur = build_models_from_payload(payload)
    max_w = payload.get("max_weight_kg")
    max_b = payload.get("max_budget_usd")
    max_w = to_float(max_w, "max_weight_kg", 2.0, 100.0) if (max_w is not None and max_w != "") else None
    max_b = to_float(max_b, "max_budget_usd", 20.0, 5000.0) if (max_b is not None and max_b != "") else None

    opt = DesignOptimizer(organ, transport, c, pcm, peltier)
    designs = opt.auto_optimize(
        duration_hours=dur,
        t_init_c=proto["ideal_init"],
        ambient_const_c=const_amb,
        use_transport=use_transport,
        h_out=h_out,
        max_weight_kg=max_w,
        max_budget_usd=max_b,
    )
    return jsonify({"organ": organ, "duration_hr": dur, "recommended_designs": designs})


@app.route("/api/inverse_design", methods=["POST"])
def api_inverse_design():
    payload = request.get_json(silent=True) or {}
    target_hr = to_float(payload.get("target_hold_hr"), "target_hold_hr", 1.0, 48.0, 10.0)
    payload["duration_hr"] = target_hr
    payload["use_transport"] = False
    payload["const_amb"] = to_float(payload.get("ambient_max_c"), "ambient_max_c", 0.0, 55.0, 38.0)
    return api_optimize()


@app.route("/api/sensitivity", methods=["POST"])
def api_sensitivity():
    payload = request.get_json(silent=True) or {}
    return jsonify(run_sensitivity_analysis(payload))


@app.route("/api/validate", methods=["POST"])
def api_validate():
    payload = request.get_json(silent=True) or {}
    return jsonify(validate_with_logger(payload))


@app.route("/api/weather", methods=["POST"])
def api_weather():
    payload = request.get_json(silent=True) or {}
    city = payload.get("city", "Cairo")
    dur = to_int(payload.get("duration_hr"), "duration_hr", 2, 36, 8)
    try:
        return jsonify(fetch_live_weather_waypoints(city, dur))
    except ValidationError:
        raise
    except Exception as exc:
        return jsonify({"error": f"Weather service unavailable: {exc}"}), 503


@app.route("/api/history", methods=["GET"])
def api_history():
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, created_at, organ, material, num_layers, pcm_enabled, "
            "safe_hold_hr, final_temp_c, viability_pct, mass_kg, cost_usd "
            "FROM simulation_runs ORDER BY id DESC LIMIT 30"
        ).fetchall()
    return jsonify({"runs": [dict(r) for r in rows]})


@app.route("/api/history/<int:run_id>", methods=["GET"])
def api_history_detail(run_id):
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM simulation_runs WHERE id = ?", (run_id,)).fetchone()
    if not row:
        return jsonify({"error": "Run not found"}), 404
    return jsonify({
        "id": row["id"],
        "created_at": row["created_at"],
        "payload": json.loads(row["payload_json"]),
        "summary": json.loads(row["summary_json"]),
    })


@app.route("/api/export/csv", methods=["POST"])
def api_export_csv():
    payload = request.get_json(silent=True) or {}
    res = run_full_backend(payload, save_history=False)
    sim = res["sim"]
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow([
        "time_hr", "t_organ_core_c", "t_organ_surf_c", "t_top_zone_c", "t_bot_zone_c",
        "t_sensor_c", "t_ai_pred_20m_c", "t_pcm_c", "pcm_melt_pct", "t_surf_c",
        "t_amb_c", "q_total_w", "viability_pct", "battery_pct"
    ])
    for i in range(len(sim["times_hr"])):
        writer.writerow([
            sim["times_hr"][i], sim["t_box"][i], sim["t_organ_surf"][i],
            sim["zones"]["t_top_zone"][i], sim["zones"]["t_bot_zone"][i],
            sim["t_sensor"][i], sim["ai_forecast"]["t_pred_20m"][i],
            sim["t_pcm"][i], sim["pcm_telemetry"]["melt_frac_curve"][i],
            sim["t_surf"][i], sim["t_amb"][i], sim["q_total_w"][i],
            sim["viability_curve"][i], sim["battery_pct_curve"][i]
        ])
    return Response(
        out.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=organsafe_2_0_simulation.csv"},
    )


@app.route("/api/export/report", methods=["POST"])
def api_export_report():
    payload = request.get_json(silent=True) or {}
    res = run_full_backend(payload, save_history=False)
    html_report = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>OrganSafe+ 2.0 Engineering Report</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 32px; color: #1e293b; }}
  pre {{ background: #f8fafc; padding: 20px; border: 1px solid #cbd5e1; border-radius: 8px; white-space: pre-wrap; }}
  @media print {{ .no-print {{ display: none; }} }}
</style>
</head>
<body>
  <button class="no-print" onclick="window.print()" style="padding:10px 18px;margin-bottom:16px;cursor:pointer;">Print / Save as PDF</button>
  <pre>{res["report_text"]}</pre>
</body>
</html>"""
    return Response(
        html_report,
        mimetype="text/html",
        headers={"Content-Disposition": "inline; filename=organsafe_2_0_report.html"},
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
