import os
import math
import datetime
import numpy as np
from flask import Flask, render_template, request, jsonify

try:
    from scipy.interpolate import interp1d
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

app = Flask(__name__)

SIGMA_SB = 5.670374419e-8

ORGAN_PROTOCOLS = {
    "Heart (القلب)": {
        "shape": "heart", "target_min": 4.0, "target_max": 8.0, "ideal_init": 4.0,
        "mass_kg": 2.2, "cp_j_kgk": 3800.0,
        "notes": "Hypothermic Preservation | Safe: 4.0°C – 8.0°C"
    },
    "Kidney (الكلية)": {
        "shape": "kidney", "target_min": 2.0, "target_max": 6.0, "ideal_init": 4.0,
        "mass_kg": 1.8, "cp_j_kgk": 3850.0,
        "notes": "Static Cold Storage (UW/HTK) | Safe: 2.0°C – 6.0°C"
    },
    "Liver (الكبد)": {
        "shape": "liver", "target_min": 2.0, "target_max": 8.0, "ideal_init": 4.0,
        "mass_kg": 3.2, "cp_j_kgk": 3820.0,
        "notes": "Static Cold Storage | Safe: 2.0°C – 8.0°C"
    },
    "Cornea (القرنية)": {
        "shape": "cornea", "target_min": 2.0, "target_max": 8.0, "ideal_init": 4.0,
        "mass_kg": 0.6, "cp_j_kgk": 3950.0,
        "notes": "Optisol-GS Medium | Safe: 2.0°C – 8.0°C"
    },
}

INSULATION_MATERIALS = {
    "Polyurethane Foam (PU)": {"k": 0.024, "density": 40.0, "cp": 1400.0, "cost_per_kg": 8.5},
    "Expanded Polystyrene (EPS)": {"k": 0.035, "density": 25.0, "cp": 1300.0, "cost_per_kg": 4.5},
    "Vacuum Insulated Panel (VIP)": {"k": 0.006, "density": 180.0, "cp": 850.0, "cost_per_kg": 42.0},
    "Silica Aerogel Blanket": {"k": 0.015, "density": 150.0, "cp": 1000.0, "cost_per_kg": 55.0},
}

TRANSPORT_SCENARIOS = {
    "Standard Trip (20→30→35→25°C)": [(0.0, 20.0), (2.0, 30.0), (4.0, 35.0), (6.0, 25.0)],
    "Desert Heatwave (28→38→44→34°C)": [(0.0, 28.0), (2.0, 38.0), (4.0, 44.0), (6.0, 34.0)],
    "Mild Air Transit (18→24→26→20°C)": [(0.0, 18.0), (2.0, 24.0), (4.0, 26.0), (6.0, 20.0)],
    "Cold Climate (8→14→16→10°C)": [(0.0, 8.0), (2.0, 14.0), (4.0, 16.0), (6.0, 10.0)],
}


class Container:
    """تصميم الصندوق وحساب الأبعاد ومساحات السطح والمقاومة الحرارية."""
    def __init__(self, name="Custom Design", length_cm=32.0, width_cm=26.0, height_cm=26.0,
                 material="Polyurethane Foam (PU)", thickness_cm=4.0, num_layers=1):
        self.name = name
        self.length_cm = max(12.0, float(length_cm))
        self.width_cm = max(12.0, float(width_cm))
        self.height_cm = max(12.0, float(height_cm))
        self.material = material if material in INSULATION_MATERIALS else "Polyurethane Foam (PU)"
        self.thickness_cm = max(0.5, float(thickness_cm))
        self.num_layers = max(1, min(3, int(num_layers)))
        self.outer_emissivity = 0.85
        self.outer_absorptivity = 0.35
        self.gasket_bridge_w_k = 0.045
        self.shell_mass_kg = 2.1
        self.shell_cost_usd = 38.0

    def get_material_props(self):
        return INSULATION_MATERIALS[self.material]

    def get_inner_dims_m(self):
        return (self.length_cm / 100.0, self.width_cm / 100.0, self.height_cm / 100.0)

    def get_layer_geometries_m(self):
        L, W, H = self.get_inner_dims_m()
        t_m = self.thickness_cm / 100.0
        layers = []
        curr_L, curr_W, curr_H = L, W, H
        for idx in range(self.num_layers):
            next_L, next_W, next_H = curr_L + 2.0 * t_m, curr_W + 2.0 * t_m, curr_H + 2.0 * t_m
            a_in = 2.0 * (curr_L * curr_W + curr_L * curr_H + curr_W * curr_H)
            a_out = 2.0 * (next_L * next_W + next_L * next_H + next_W * next_H)
            a_mean = math.sqrt(a_in * a_out)
            vol = (next_L * next_W * next_H) - (curr_L * curr_W * curr_H)
            layers.append({
                "layer_index": idx + 1,
                "inner_dims": (curr_L, curr_W, curr_H),
                "outer_dims": (next_L, next_W, next_H),
                "thickness_m": t_m,
                "a_mean": a_mean,
                "volume_m3": vol,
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

    def inner_volume_liters(self):
        L, W, H = self.get_inner_dims_m()
        return L * W * H * 1000.0

    def total_thickness_cm(self):
        return self.thickness_cm * self.num_layers

    def conductive_resistance(self):
        k = self.get_material_props()["k"]
        r_cond = sum(l["thickness_m"] / (k * l["a_mean"]) for l in self.get_layer_geometries_m())
        if self.num_layers > 1:
            r_cond += (self.num_layers - 1) * 0.08
        return 1.0 / ((1.0 / r_cond) + self.gasket_bridge_w_k)

    def total_thermal_resistance(self, h_in=5.0, h_out=12.0):
        return (1.0 / (h_in * self.inner_surface_area())) + self.conductive_resistance() + (1.0 / (h_out * self.outer_surface_area()))

    def overall_u_value(self, h_in=5.0, h_out=12.0):
        return 1.0 / (self.total_thermal_resistance(h_in, h_out) * self.outer_surface_area())

    def insulation_mass_kg(self):
        rho = self.get_material_props()["density"]
        return sum(l["volume_m3"] for l in self.get_layer_geometries_m()) * rho

    def total_mass_kg(self, pcm_mass_kg=0.0):
        return self.shell_mass_kg + self.insulation_mass_kg() + pcm_mass_kg

    def estimated_cost_usd(self, pcm_enabled=False, pcm_mass_kg=0.0):
        ins_cost = self.insulation_mass_kg() * self.get_material_props()["cost_per_kg"]
        layer_cost = (self.num_layers - 1) * 8.0
        pcm_cost = (pcm_mass_kg * 18.0 + 12.0) if pcm_enabled else 0.0
        return self.shell_cost_usd + ins_cost + layer_cost + pcm_cost


class PCMModel:
    """محاكاة مادة تغيير الطور والطاقة الكامنة."""
    def __init__(self, enabled=True, mass_kg=1.5, t_melt_c=4.5, latent_heat_kj_kg=220.0, specific_heat_kj_kgk=2.1):
        self.enabled = bool(enabled)
        self.mass_kg = max(0.1, float(mass_kg))
        self.t_melt_c = float(t_melt_c)
        self.latent_heat_kj_kg = max(10.0, float(latent_heat_kj_kg))
        self.specific_heat_kj_kgk = max(0.5, float(specific_heat_kj_kgk))
        self.mushy_half_band = 0.35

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


class TransportModel:
    """محاكاة ظروف الرحلة وتغير درجة حرارة البيئة والتأخير والإشعاع الشمسي."""
    def __init__(self, waypoints=None, delay_hours=0.0, solar_irradiance_wm2=250.0):
        self.waypoints = waypoints if waypoints else [(0.0, 20.0), (2.0, 30.0), (4.0, 35.0), (6.0, 25.0)]
        self.waypoints = sorted([(float(t), float(temp)) for t, temp in self.waypoints], key=lambda x: x[0])
        self.delay_hours = max(0.0, float(delay_hours))
        self.solar_irradiance_wm2 = max(0.0, float(solar_irradiance_wm2))

    def total_duration_hours(self):
        return (self.waypoints[-1][0] if self.waypoints else 6.0) + self.delay_hours

    def ambient_temperature_at(self, time_hours):
        times = [w[0] for w in self.waypoints]
        temps = [w[1] for w in self.waypoints]
        if time_hours >= times[-1]:
            return temps[-1] + (3.5 if self.delay_hours > 0 and time_hours > times[-1] else 0.0)
        if HAS_SCIPY and len(times) >= 2:
            return float(interp1d(times, temps, kind="linear", fill_value="extrapolate")(time_hours))
        return float(np.interp(time_hours, times, temps))


class ThermalModel:
    """حساب انتقال الحرارة: Conduction + Convection + Radiation + Solar Load."""
    def __init__(self, container: Container, h_in=5.0, h_out=12.0, solar_wm2=250.0):
        self.container = container
        self.h_in = float(h_in)
        self.h_out = float(h_out)
        self.solar_wm2 = max(0.0, float(solar_wm2))

    def solve_steady_flux(self, t_box_c, t_amb_c):
        r_internal = (1.0 / (self.h_in * self.container.inner_surface_area())) + self.container.conductive_resistance()
        a_out = self.container.outer_surface_area()
        a_top = self.container.top_surface_area()
        eps = self.container.outer_emissivity
        q_solar = self.container.outer_absorptivity * self.solar_wm2 * a_top
        t_amb_k = t_amb_c + 273.15
        t_surf_c = t_amb_c - 0.08 * (t_amb_c - t_box_c)
        for _ in range(7):
            t_surf_k = t_surf_c + 273.15
            h_rad = eps * SIGMA_SB * (t_amb_k**2 + t_surf_k**2) * (t_amb_k + t_surf_k)
            r_ext = 1.0 / ((self.h_out + h_rad) * a_out)
            t_surf_new = (t_box_c / r_internal + t_amb_c / r_ext + q_solar) / (1.0 / r_internal + 1.0 / r_ext)
            t_surf_c = 0.6 * t_surf_new + 0.4 * t_surf_c
        t_surf_k = t_surf_c + 273.15
        return {
            "q_total_w": (t_surf_c - t_box_c) / r_internal,
            "q_conv_w": self.h_out * a_out * (t_amb_c - t_surf_c),
            "q_rad_w": eps * SIGMA_SB * a_out * (t_amb_k**4 - t_surf_k**4),
            "q_solar_w": q_solar,
            "t_surf_c": t_surf_c,
        }


class EnergyBalance:
    """حل معادلة اتزان الطاقة الزمني + توليد الخرائط الحرارية ثنائية الأبعاد."""
    def __init__(self, container: Container, thermal_model: ThermalModel, pcm_model: PCMModel, organ_name="Heart (القلب)"):
        self.container = container
        self.thermal_model = thermal_model
        self.pcm_model = pcm_model
        self.organ_name = organ_name

    def run(self, duration_hours=8.0, t_init_c=4.0, ambient_const_c=30.0, transport_model: TransportModel = None, dt_seconds=30.0):
        proto = ORGAN_PROTOCOLS[self.organ_name]
        c_payload = proto["mass_kg"] * proto["cp_j_kgk"] + 900.0
        n_steps = max(24, int((duration_hours * 3600.0) / dt_seconds))
        times_hr = np.zeros(n_steps + 1)
        t_box = np.zeros(n_steps + 1)
        t_amb = np.zeros(n_steps + 1)
        t_surf = np.zeros(n_steps + 1)
        t_pcm = np.zeros(n_steps + 1)
        pcm_melt_frac = np.zeros(n_steps + 1)
        q_total_arr = np.zeros(n_steps + 1)
        q_conv_arr = np.zeros(n_steps + 1)
        q_rad_arr = np.zeros(n_steps + 1)
        t_curr = float(t_init_c)
        pcm_enthalpy = self.pcm_model.enthalpy_from_temp(t_init_c) if self.pcm_model.enabled else 0.0
        r_pcm_coupling = 0.14
        cum_heat_j = 0.0
        frame_indices = set(np.linspace(0, n_steps, 25, dtype=int).tolist())
        heatmap_frames = []
        for i in range(n_steps + 1):
            hr = (i * dt_seconds) / 3600.0
            times_hr[i] = hr
            amb_c = transport_model.ambient_temperature_at(hr) if transport_model is not None else float(ambient_const_c)
            t_amb[i] = amb_c
            flux = self.thermal_model.solve_steady_flux(t_curr, amb_c)
            q_in = flux["q_total_w"]
            t_box[i] = t_curr
            t_surf[i] = flux["t_surf_c"]
            q_total_arr[i] = q_in
            q_conv_arr[i] = flux["q_conv_w"]
            q_rad_arr[i] = flux["q_rad_w"]
            if self.pcm_model.enabled:
                curr_t_pcm, melt_f = self.pcm_model.temp_and_melt_from_enthalpy(pcm_enthalpy)
                t_pcm[i] = curr_t_pcm
                pcm_melt_frac[i] = melt_f
                q_to_pcm = (t_curr - curr_t_pcm) / r_pcm_coupling
            else:
                t_pcm[i] = t_curr
                pcm_melt_frac[i] = 0.0
                q_to_pcm = 0.0
            if i in frame_indices:
                heatmap_frames.append({
                    "hr": round(hr, 2),
                    "t_box": round(float(t_curr), 2),
                    "t_amb": round(float(amb_c), 2),
                    "t_surf": round(float(flux["t_surf_c"]), 2),
                    "t_pcm": round(float(t_pcm[i]), 2),
                    "q_w": round(float(q_in), 2),
                    "melt_frac": round(float(pcm_melt_frac[i]), 3),
                    "melt_pct": round(float(pcm_melt_frac[i] * 100.0), 1),
                    "field": self._compute_cross_section_heatmap(t_curr, t_pcm[i], flux["t_surf_c"], amb_c),
                })
            if i < n_steps:
                cum_heat_j += max(0.0, q_in) * dt_seconds
                t_curr += ((q_in - q_to_pcm) * dt_seconds) / c_payload
                if self.pcm_model.enabled:
                    pcm_enthalpy += q_to_pcm * dt_seconds
        safe_min, safe_max = proto["target_min"], proto["target_max"]
        in_safe = (t_box >= safe_min) & (t_box <= safe_max)
        exceed_idx = np.where(t_box > safe_max)[0]
        safe_hold_hr = times_hr[exceed_idx[0]] if len(exceed_idx) > 0 else duration_hours
        plot_idx = np.linspace(0, n_steps, min(100, n_steps + 1), dtype=int)
        return {
            "times_hr": np.round(times_hr[plot_idx], 3).tolist(),
            "t_box": np.round(t_box[plot_idx], 2).tolist(),
            "t_amb": np.round(t_amb[plot_idx], 2).tolist(),
            "t_surf": np.round(t_surf[plot_idx], 2).tolist(),
            "t_pcm": np.round(t_pcm[plot_idx], 2).tolist(),
            "q_total_w": np.round(q_total_arr[plot_idx], 2).tolist(),
            "q_conv_w": np.round(q_conv_arr[plot_idx], 2).tolist(),
            "q_rad_w": np.round(q_rad_arr[plot_idx], 2).tolist(),
            "total_heat_kj": round(cum_heat_j / 1000.0, 2),
            "final_temp_c": round(float(t_box[-1]), 2),
            "max_temp_c": round(float(np.max(t_box)), 2),
            "safe_hold_hr": round(float(safe_hold_hr), 2),
            "safe_min": safe_min,
            "safe_max": safe_max,
            "in_safe_pct": round(float(np.mean(in_safe) * 100.0), 1),
            "pcm_melt_end_pct": round(float(pcm_melt_frac[-1] * 100.0), 1),
            "heatmap_frames": heatmap_frames,
        }

    def _compute_cross_section_heatmap(self, t_box_c, t_pcm_c, t_surf_c, t_amb_c, grid_n=36):
        L_in, _, H_in = self.container.get_inner_dims_m()
        L_out, _, H_out = self.container.get_outer_dims_m()
        x = np.linspace(-L_out * 0.62, L_out * 0.62, grid_n)
        y = np.linspace(-H_out * 0.62, H_out * 0.62, grid_n)
        X, Y = np.meshgrid(x, y)
        dx_wall = max((L_out - L_in) / 2.0, 1e-4)
        dy_wall = max((H_out - H_in) / 2.0, 1e-4)
        ex = np.maximum(0.0, np.abs(X) - L_in / 2.0) / dx_wall
        ey = np.maximum(0.0, np.abs(Y) - H_in / 2.0) / dy_wall
        inside_mask = (np.abs(X) <= L_in / 2.0) & (np.abs(Y) <= H_in / 2.0)
        outside_mask = (np.abs(X) > L_out / 2.0) | (np.abs(Y) > H_out / 2.0)
        wall_mask = (~inside_mask) & (~outside_mask)
        field = np.zeros_like(X)
        field[inside_mask] = t_box_c
        if self.pcm_model.enabled:
            pcm_mask = inside_mask & (np.abs(X) > L_in * 0.34) & (np.abs(Y) < H_in * 0.38)
            field[pcm_mask] = t_pcm_c
        wall_frac = np.clip(np.maximum(ex, ey), 0.0, 1.0)
        field[wall_mask] = t_box_c + wall_frac[wall_mask] * (t_surf_c - t_box_c)
        field[outside_mask] = t_amb_c
        return np.round(field, 1).tolist()


class DesignOptimizer:
    """مقارنة التصميمات (Design A / B / C) واختيار التصميم الأفضل."""
    def __init__(self, organ_name, transport_model: TransportModel, base_container: Container, base_pcm: PCMModel):
        self.organ_name = organ_name
        self.transport_model = transport_model
        self.base_container = base_container
        self.base_pcm = base_pcm

    def evaluate_designs(self, duration_hours=8.0, t_init_c=4.0, ambient_const_c=30.0,
                         use_transport=True, h_out=12.0, w_stability=0.55, w_weight=0.25, w_cost=0.20):
        c_a = Container("Design A (1-Layer)", self.base_container.length_cm, self.base_container.width_cm,
                        self.base_container.height_cm, self.base_container.material, self.base_container.thickness_cm, 1)
        p_a = PCMModel(enabled=False)

        c_b = Container("Design B (2-Layer)", self.base_container.length_cm, self.base_container.width_cm,
                        self.base_container.height_cm, self.base_container.material, self.base_container.thickness_cm, 2)
        p_b = PCMModel(enabled=False)

        c_c = Container("Design C (2-Layer + PCM)", self.base_container.length_cm, self.base_container.width_cm,
                        self.base_container.height_cm, self.base_container.material, self.base_container.thickness_cm, 2)
        p_c = PCMModel(
            enabled=True,
            mass_kg=self.base_pcm.mass_kg,
            t_melt_c=self.base_pcm.t_melt_c,
            latent_heat_kj_kg=self.base_pcm.latent_heat_kj_kg,
            specific_heat_kj_kgk=self.base_pcm.specific_heat_kj_kgk,
        )
        results = []
        t_mod = self.transport_model if use_transport else None
        for cont, pcm in [(c_a, p_a), (c_b, p_b), (c_c, p_c)]:
            tm = ThermalModel(cont, h_out=h_out, solar_wm2=self.transport_model.solar_irradiance_wm2)
            eb = EnergyBalance(cont, tm, pcm, organ_name=self.organ_name)
            sim = eb.run(duration_hours=duration_hours, t_init_c=t_init_c,
                         ambient_const_c=ambient_const_c, transport_model=t_mod, dt_seconds=35.0)
            mass = round(cont.total_mass_kg(pcm.mass_kg if pcm.enabled else 0.0), 2)
            cost = round(cont.estimated_cost_usd(pcm.enabled, pcm.mass_kg), 2)
            results.append({
                "name": cont.name,
                "times_hr": sim["times_hr"],
                "t_box": sim["t_box"],
                "safe_min": sim["safe_min"],
                "safe_max": sim["safe_max"],
                "in_safe_pct": sim["in_safe_pct"],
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
            stab_norm = (r["safe_hold_hr"] / max_hold) * 0.7 + (r["in_safe_pct"] / 100.0) * 0.3
            r["score"] = round((ws * stab_norm + ww * (min_mass / r["mass_kg"]) + wc * (min_cost / r["cost_usd"])) * 100.0, 1)
        best = max(results, key=lambda x: x["score"])
        return results, best


def run_full_backend(payload):
    organ = payload.get("organ", "Heart (القلب)")
    if organ not in ORGAN_PROTOCOLS:
        organ = "Heart (القلب)"
    proto = ORGAN_PROTOCOLS[organ]
    c = Container(
        name=f"Design ({payload.get('num_layers', 1)}L)",
        length_cm=payload.get("length_cm", 32.0),
        width_cm=payload.get("width_cm", 26.0),
        height_cm=payload.get("height_cm", 26.0),
        material=payload.get("material", "Polyurethane Foam (PU)"),
        thickness_cm=payload.get("thickness_cm", 4.0),
        num_layers=payload.get("num_layers", 1),
    )
    pcm = PCMModel(
        enabled=payload.get("pcm_enabled", True),
        mass_kg=payload.get("pcm_mass", 1.5),
        t_melt_c=payload.get("pcm_tmelt", 4.5),
        latent_heat_kj_kg=payload.get("pcm_latent", 220.0),
        specific_heat_kj_kgk=2.1,
    )
    scenario = payload.get("scenario", "Standard Trip (20→30→35→25°C)")
    waypoints = TRANSPORT_SCENARIOS.get(scenario, TRANSPORT_SCENARIOS["Standard Trip (20→30→35→25°C)"])
    delay_hr = max(0.0, min(24.0, float(payload.get("delay_hr", 0.0))))
    solar_wm2 = max(0.0, min(1500.0, float(payload.get("solar_wm2", 250.0))))
    h_out = max(1.0, min(100.0, float(payload.get("h_out", 12.0))))
    use_transport = bool(payload.get("use_transport", True))
    const_amb = float(payload.get("const_amb", 32.0))
    dur_input = max(1.0, min(48.0, float(payload.get("duration_hr", 8.0))))

    transport = TransportModel(waypoints=waypoints, delay_hours=delay_hr, solar_irradiance_wm2=solar_wm2)
    dur = max(dur_input, transport.total_duration_hours()) if use_transport else dur_input
    tm = ThermalModel(c, h_in=5.0, h_out=h_out, solar_wm2=solar_wm2)
    eb = EnergyBalance(c, tm, pcm, organ_name=organ)
    sim = eb.run(
        duration_hours=dur,
        t_init_c=proto["ideal_init"],
        ambient_const_c=const_amb,
        transport_model=transport if use_transport else None,
        dt_seconds=30.0,
    )
    crit = payload.get("criteria", "balanced")
    if crit == "safety":
        ws, ww, wc = 0.80, 0.10, 0.10
    elif crit == "budget":
        ws, ww, wc = 0.30, 0.35, 0.35
    else:
        ws, ww, wc = 0.55, 0.25, 0.20

    opt = DesignOptimizer(organ, transport, c, pcm)
    comp_results, best = opt.evaluate_designs(
        duration_hours=dur, t_init_c=proto["ideal_init"], ambient_const_c=const_amb,
        use_transport=use_transport, h_out=h_out, w_stability=ws, w_weight=ww, w_cost=wc
    )

    r_tot = round(c.total_thermal_resistance(h_out=h_out), 3)
    u_val = round(c.overall_u_value(h_out=h_out), 3)
    mass = round(c.total_mass_kg(pcm.mass_kg if pcm.enabled else 0.0), 2)
    cost = round(c.estimated_cost_usd(pcm.enabled, pcm.mass_kg), 2)
    pcm_cap = round(pcm.total_latent_capacity_kj(), 1)

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report_lines = [
        "========================================================================",
        "                 OrganSafe+ ENGINEERING SIMULATION REPORT               ",
        "========================================================================",
        f"Generated On : {now_str}",
        "Disclaimer   : Educational Biomedical Engineering Simulation Only.",
        "               Not a Certified Medical Device.",
        "",
        "1. ORGAN & PRESERVATION PROTOCOL",
        "------------------------------------------------------------------------",
        f"  Organ Selected     : {organ}",
        f"  Protocol Notes     : {proto['notes']}",
        f"  Safe Temp Window   : {proto['target_min']:.1f} °C  to  {proto['target_max']:.1f} °C",
        "",
        "2. CONTAINER GEOMETRY & INSULATION",
        "------------------------------------------------------------------------",
        f"  Inner Dimensions   : {c.length_cm:.1f} × {c.width_cm:.1f} × {c.height_cm:.1f} cm ({c.inner_volume_liters():.2f} L)",
        f"  Insulation Material: {c.material} (k = {c.get_material_props()['k']:.4f} W/m·K)",
        f"  Wall Configuration : {c.num_layers} Layer(s) × {c.thickness_cm:.1f} cm = {c.total_thickness_cm():.1f} cm",
        f"  Inner/Outer Area   : {c.inner_surface_area():.3f} m² / {c.outer_surface_area():.3f} m²",
        f"  Thermal Resistance : {r_tot:.3f} K/W  (U-Value = {u_val:.3f} W/m²·K)",
        f"  Total Mass & Cost  : {mass:.2f} kg  |  ${cost:.2f}",
        "",
        "3. PCM & ENVIRONMENTAL CONDITIONS",
        "------------------------------------------------------------------------",
        f"  PCM Status         : {'ENABLED' if pcm.enabled else 'DISABLED'}",
        f"  PCM Specifications : {pcm.mass_kg:.2f} kg | T_melt = {pcm.t_melt_c:.1f}°C | Capacity = {pcm_cap:.1f} kJ",
        f"  Trip Conditions    : {'Dynamic (' + scenario + ')' if use_transport else f'Constant {const_amb:.1f}°C'}",
        f"  Delay / Solar/ Wind: +{delay_hr:.1f}h delay | {solar_wm2:.0f} W/m² solar | h_out = {h_out:.0f} W/m²K",
        "",
        "4. THERMAL SIMULATION RESULTS",
        "------------------------------------------------------------------------",
        f"  Duration           : {dur:.2f} hours",
        f"  Final Organ Temp   : {sim['final_temp_c']:.2f} °C  (Max: {sim['max_temp_c']:.2f} °C)",
        f"  Safe Hold Time     : {sim['safe_hold_hr']:.2f} hours ({sim['in_safe_pct']:.1f}% inside safe band)",
        f"  Total Heat Gain    : {sim['total_heat_kj']:.2f} kJ",
        "",
        "5. DESIGN COMPARISON & OPTIMIZATION (A vs B vs C)",
        "------------------------------------------------------------------------",
    ]
    for item in comp_results:
        report_lines.append(
            f"  • {item['name']:24s} | Hold: {item['safe_hold_hr']:5.2f}h | "
            f"Final: {item['final_temp_c']:5.2f}°C | Mass: {item['mass_kg']:5.2f}kg | "
            f"Cost: ${item['cost_usd']:6.2f} | Score: {item['score']:5.1f}"
        )
    report_lines.append(f"\n  ★ RECOMMENDED DESIGN: {best['name']} (Score {best['score']:.1f}/100)")

    return {
        "organ": organ,
        "organ_shape": proto["shape"],
        "protocol_notes": proto["notes"],
        "container": {
            "length_cm": c.length_cm, "width_cm": c.width_cm, "height_cm": c.height_cm,
            "thickness_cm": c.thickness_cm, "num_layers": c.num_layers,
            "material": c.material, "r_tot": r_tot, "u_val": u_val,
            "volume_l": round(c.inner_volume_liters(), 2),
            "mass_kg": mass, "cost_usd": cost,
        },
        "pcm": {
            "enabled": pcm.enabled, "mass_kg": pcm.mass_kg,
            "t_melt_c": pcm.t_melt_c, "capacity_kj": pcm_cap,
        },
        "env": {"solar_wm2": solar_wm2, "h_out": h_out, "delay_hr": delay_hr},
        "sim": sim,
        "comparison": {"results": comp_results, "best": best},
        "report_text": "\n".join(report_lines),
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/simulate", methods=["POST"])
def api_simulate():
    payload = request.get_json(silent=True) or {}
    result = run_full_backend(payload)
    return jsonify(result)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)