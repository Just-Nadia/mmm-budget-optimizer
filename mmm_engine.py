import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_percentage_error, r2_score
from sklearn.preprocessing import StandardScaler


def geometric_adstock(x: np.ndarray, alpha: float) -> np.ndarray:
    adstocked = x.astype(float).copy()
    for t in range(1, len(x)):
        adstocked[t] = x[t] + alpha * adstocked[t - 1]
    return adstocked


def hill_saturation(x: np.ndarray, half_saturation: float, slope: float) -> np.ndarray:
    return (x ** slope) / (x ** slope + half_saturation ** slope)


def generate_mmm_dataset(n_weeks: int = 156, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    dates = pd.date_range(start="2023-01-02", periods=n_weeks, freq="W-MON")
    t = np.arange(n_weeks)

    trend = 1000 + 1.5 * t
    seasonality = 150 * np.sin(2 * np.pi * t / 52) + 80 * np.cos(4 * np.pi * t / 52)
    ny_spike = np.where((t % 52 >= 50), 350.0, 0.0)
    base_sales = trend + seasonality + ny_spike

    tv_flights = (np.sin(2 * np.pi * t / 26) > 0.2).astype(float)
    spend_tv = tv_flights * np.random.uniform(800, 1500, size=n_weeks)
    spend_digital = np.random.uniform(300, 700, size=n_weeks) + 0.25 * spend_tv
    spend_bloggers = np.random.choice((0.0, 400.0, 800.0), size=n_weeks, p=(0.6, 0.25, 0.15))
    promo_discount = np.random.choice((0.0, 0.10, 0.20), size=n_weeks, p=(0.65, 0.25, 0.10))

    c_tv = 1650.0 * hill_saturation(geometric_adstock(spend_tv, 0.65), 1800.0, 1.2)
    c_dig = 1250.0 * hill_saturation(geometric_adstock(spend_digital, 0.20), 900.0, 1.0)
    c_blog = 950.0 * hill_saturation(geometric_adstock(spend_bloggers, 0.35), 600.0, 1.5)
    c_promo = 2100.0 * promo_discount

    noise = np.random.normal(0, 75, size=n_weeks)
    sales = base_sales + c_tv + c_dig + c_blog + c_promo + noise

    return pd.DataFrame({
        "date": dates,
        "sales": np.round(sales, 2),
        "spend_tv": np.round(spend_tv, 2),
        "spend_digital": np.round(spend_digital, 2),
        "spend_bloggers": np.round(spend_bloggers, 2),
        "promo_discount": promo_discount,
    })


class MarketingMixModel:
    def __init__(self, channels: list[str], channel_priors: dict = None, ridge_alpha: float = 1.0):
        self.channels = channels
        self.channel_priors = channel_priors or {}
        self.ridge_alpha = ridge_alpha
        self.channel_params = {}
        self.regressor = Ridge(alpha=ridge_alpha, fit_intercept=True)
        self.scaler = StandardScaler()
        self.feature_names = []
        self.ctrl_cols = []
        self.has_promo = False

    def _build_base_features(self, df: pd.DataFrame, fit_scaler: bool = False) -> pd.DataFrame:
        t = np.arange(len(df))
        features = pd.DataFrame(index=df.index)
        features["trend"] = t / max(len(df), 1)
        features["sin_1"] = np.sin(2 * np.pi * t / 52)
        features["cos_1"] = np.cos(2 * np.pi * t / 52)
        features["sin_2"] = np.sin(4 * np.pi * t / 52)
        features["cos_2"] = np.cos(4 * np.pi * t / 52)
        features["ny_spike"] = (pd.to_datetime(df["date"]).dt.isocalendar().week >= 51).astype(float)

        # Подхватываем внешние контрольные факторы (конкуренты, рассылки, события)
        self.ctrl_cols = [c for c in df.columns if c.startswith("ctrl_")]
        if self.ctrl_cols:
            ctrl_data = df[self.ctrl_cols].astype(float)
            if fit_scaler:
                scaled_ctrl = self.scaler.fit_transform(ctrl_data)
            else:
                scaled_ctrl = self.scaler.transform(ctrl_data)
            for idx, col in enumerate(self.ctrl_cols):
                features[col] = scaled_ctrl[:, idx]

        if "promo_discount" in df.columns:
            self.has_promo = True
            features["promo_discount"] = df["promo_discount"].values
        return features

    def _transform_channels(self, df: pd.DataFrame, params: dict) -> pd.DataFrame:
        transformed = pd.DataFrame(index=df.index)
        for ch in self.channels:
            raw_spend = df[f"spend_{ch}"].values
            adstocked = geometric_adstock(raw_spend, params[ch]["alpha"])
            saturated = hill_saturation(adstocked, params[ch]["K"], params[ch]["S"])
            transformed[f"media_{ch}"] = saturated
        return transformed

    def fit(self, df: pd.DataFrame, target_col: str = "sales"):
        y = df[target_col].values
        base_X = self._build_base_features(df, fit_scaler=True)

        bounds = []
        for ch in self.channels:
            max_spend = max(float(df[f"spend_{ch}"].max()), 1.0)
            prior = self.channel_priors.get(ch, {})
            bounds.extend((
                prior.get("alpha", (0.05, 0.80)),
                prior.get("K", (max_spend * 0.3, max_spend * 2.0)),
                prior.get("S", (0.7, 2.0)),
            ))

        n_pos = len(self.channels) + (1 if self.has_promo else 0)

        def loss_function(theta):
            current_params = {
                ch: {"alpha": theta[i * 3], "K": theta[i * 3 + 1], "S": theta[i * 3 + 2]}
                for i, ch in enumerate(self.channels)
            }
            media_X = self._transform_channels(df, current_params)
            X = pd.concat((base_X, media_X), axis=1)
            reg = Ridge(alpha=self.ridge_alpha).fit(X, y)
            preds = reg.predict(X)
            positive_coefs = reg.coef_[-n_pos:]
            penalty = np.sum(np.minimum(0, positive_coefs) ** 2) * 1e7
            return np.mean((y - preds) ** 2) + penalty

        res = differential_evolution(loss_function, bounds=bounds, seed=42, maxiter=100, polish=True)
        self.channel_params = {
            ch: {"alpha": res.x[i * 3], "K": res.x[i * 3 + 1], "S": res.x[i * 3 + 2]}
            for i, ch in enumerate(self.channels)
        }

        media_X = self._transform_channels(df, self.channel_params)
        X_full = pd.concat((base_X, media_X), axis=1)
        self.feature_names = list(X_full.columns)
        self.regressor = Ridge(alpha=self.ridge_alpha).fit(X_full, y)
        return self

    def decompose(self, df: pd.DataFrame) -> pd.DataFrame:
        base_X = self._build_base_features(df, fit_scaler=False)
        media_X = self._transform_channels(df, self.channel_params)
        X_full = pd.concat((base_X, media_X), axis=1)

        coefs = dict(zip(self.feature_names, self.regressor.coef_))
        decomp = pd.DataFrame({"date": pd.to_datetime(df["date"])})

        base_cols = ["trend", "sin_1", "cos_1", "sin_2", "cos_2", "ny_spike"]
        decomp["Base Demand"] = self.regressor.intercept_ + sum(X_full[c] * coefs[c] for c in base_cols)

        # Контрольные факторы — отдельными полосами, чтобы был виден их вклад
        for ctrl in self.ctrl_cols:
            decomp[ctrl] = X_full[ctrl] * coefs[ctrl]

        if self.has_promo and "promo_discount" in X_full.columns:
            decomp["Promo"] = X_full["promo_discount"] * coefs["promo_discount"]

        for ch in self.channels:
            decomp[ch.upper()] = X_full[f"media_{ch}"] * coefs[f"media_{ch}"]

        comp_cols = [c for c in decomp.columns if c != "date"]
        decomp["Predicted"] = decomp[comp_cols].sum(axis=1)
        return decomp


class BudgetOptimizer:
    def __init__(self, model: MarketingMixModel):
        self.model = model
        self.channels = model.channels
        self.coefs = dict(zip(model.feature_names, model.regressor.coef_))

    def predict_channel_response(self, channel: str, spend_levels: np.ndarray) -> np.ndarray:
        params = self.model.channel_params[channel]
        beta = self.coefs[f"media_{channel}"]
        steady_state_adstock = spend_levels / (1.0 - params["alpha"])
        return beta * hill_saturation(steady_state_adstock, params["K"], params["S"])

    def optimize_allocation(self, total_weekly_budget: float, channel_bounds: dict) -> pd.DataFrame:
        bounds = [channel_bounds[ch] for ch in self.channels]
        init_spend = np.full(len(self.channels), total_weekly_budget / len(self.channels))

        def objective(spends):
            return -sum(
                float(self.predict_channel_response(ch, np.array((spends[i],))).item())
                for i, ch in enumerate(self.channels)
            )

        constraints = {"type": "eq", "fun": lambda spends: np.sum(spends) - total_weekly_budget}
        res = minimize(objective, init_spend, method="SLSQP", bounds=bounds, constraints=constraints)

        rows = []
        for i, ch in enumerate(self.channels):
            opt_s = float(res.x[i])
            opt_sales = float(self.predict_channel_response(ch, np.array((opt_s,))).item())
            next_sales = float(self.predict_channel_response(ch, np.array((opt_s + 10.0,))).item())
            rows.append({
                "Канал": ch.upper(),
                "Опт. бюджет (тыс. ₽/нед)": round(opt_s, 1),
                "Доля бюджета (%)": round(opt_s / total_weekly_budget * 100, 1),
                "Прогноз выручки (тыс. ₽/нед)": round(opt_sales, 1),
                "Средний ROI": round(opt_sales / opt_s, 2) if opt_s > 0 else 0.0,
                "Предельный ROI (Marginal)": round((next_sales - opt_sales) / 10.0, 3),
            })
        return pd.DataFrame(rows)


def evaluate_and_fit(df: pd.DataFrame):
    channels = [c.replace("spend_", "") for c in df.columns if c.startswith("spend_")]
    priors = {
        # Синтетический датасет
        "tv": {"alpha": (0.40, 0.75)},
        "digital": {"alpha": (0.05, 0.30)},
        "bloggers": {"alpha": (0.20, 0.50)},
        # Robyn benchmark (example_no_controls.csv / example_with_controls.csv)
        "ooh": {"alpha": (0.10, 0.40)},
        "print": {"alpha": (0.05, 0.30)},
        "social": {"alpha": (0.05, 0.30)},
        "search": {"alpha": (0.05, 0.25)},
    }
    split_idx = max(int(len(df) * 0.8), len(df) - 26)
    val_model = MarketingMixModel(channels, priors, ridge_alpha=1.0).fit(df.iloc[:split_idx])
    test_decomp = val_model.decompose(df.iloc[split_idx:])
    mape = mean_absolute_percentage_error(df.iloc[split_idx:]["sales"], test_decomp["Predicted"])
    r2 = r2_score(df.iloc[split_idx:]["sales"], test_decomp["Predicted"])

    full_model = MarketingMixModel(channels, priors, ridge_alpha=1.0).fit(df)
    return full_model, channels, mape, r2