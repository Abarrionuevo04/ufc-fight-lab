"""UFC Fight Lab – prediction model (layer 2).

Shared by the Streamlit app (app/app.py) and the modelling notebook (notebooks/02_model.ipynb),
so both always use exactly the same features and model.

Main ideas
- One row per fighter per fight: every fight appears twice (once from each side), so the model
  cannot learn the shortcut "the red corner wins".
- Only information known BEFORE the fight is used (no data leakage).
- The final probability is symmetric: P(A beats B) = average of A's view and 1 - B's view.
- Time split for evaluation: train on 2010-2020, test on 2021-2026 (fights the model never saw).
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Pre-fight statistics taken from the dataset: our name -> dataset column suffix
STATS = {
    "age": "age", "reach": "Reach_cms", "height": "Height_cms",
    "wins": "wins", "losses": "losses",
    "win_streak": "current_win_streak", "lose_streak": "current_lose_streak",
    "rounds": "total_rounds_fought",
    "sig_str": "avg_SIG_STR_landed", "sig_pct": "avg_SIG_STR_pct",
    "td": "avg_TD_landed", "td_pct": "avg_TD_pct", "sub_att": "avg_SUB_ATT",
    "wins_ko": "win_by_KO/TKO", "wins_sub": "win_by_Submission",
    "odds": "odds",
}
DIFF_STATS = ["age", "reach", "height", "wins", "losses", "win_streak", "lose_streak", "rounds",
              "sig_str", "sig_pct", "td", "td_pct", "sub_att", "wins_ko", "wins_sub"]

DATA_FEATURES = ([f"{s}_diff" for s in DIFF_STATS]
                 + ["win_pct_diff", "prev_ko_loss", "opp_prev_ko_loss", "layoff_diff",
                    "age", "opp_age", "southpaw", "opp_southpaw"])
ODDS_FEATURES = DATA_FEATURES + ["market_prob"]

# Readable groups of features (used to explain each prediction)
FEATURE_GROUPS = {
    "Age": ["age_diff", "age", "opp_age"],
    "Reach": ["reach_diff"],
    "Height": ["height_diff"],
    "Experience & record": ["wins_diff", "losses_diff", "rounds_diff", "win_pct_diff"],
    "Current form (streaks)": ["win_streak_diff", "lose_streak_diff"],
    "Striking": ["sig_str_diff", "sig_pct_diff", "wins_ko_diff"],
    "Grappling": ["td_diff", "td_pct_diff", "sub_att_diff", "wins_sub_diff"],
    "Coming off a KO": ["prev_ko_loss", "opp_prev_ko_loss"],
    "Activity (time since last fight)": ["layoff_diff"],
    "Stance": ["southpaw", "opp_southpaw"],
    "Bookmakers' odds": ["market_prob"],
}


# Fighters who changed their name during their UFC career: old name -> current name.
# Without this, one career is split into two "different" fighters.
NAME_ALIASES = {
    "Bobby Green": "King Green",      # changed his name in 2023
}


def normalise_names(fights):
    """Use one name per fighter (see NAME_ALIASES)."""
    fights = fights.copy()
    for col in ["R_fighter", "B_fighter"]:
        fights[col] = fights[col].replace(NAME_ALIASES)
    return fights


def implied_prob(odds):
    """American odds -> probability according to the bookmakers (with their margin)."""
    odds = np.asarray(odds, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(odds < 0, -odds / (-odds + 100), 100 / (odds + 100))


def build_rows(fights):
    """Fighter-level table: one row per fighter per fight, with the opponent's stats and our
    engineered features (coming off a KO, days since last fight). `fights` may include future
    fights without a winner (Winner = NaN): they get won = NaN."""
    df = normalise_names(fights)
    df["date"] = pd.to_datetime(df["date"])
    df["fight_id"] = np.arange(len(df))
    rows = []
    for corner, opp, colour in [("R", "B", "Red"), ("B", "R", "Blue")]:
        d = pd.DataFrame({
            "fight_id": df["fight_id"], "date": df["date"],
            "fighter": df[f"{corner}_fighter"], "opponent": df[f"{opp}_fighter"],
            "weight_class": df["weight_class"],
            "won": np.where(df["Winner"].isin(["Red", "Blue"]), (df["Winner"] == colour).astype(float), np.nan),
            "finish": df["finish"], "finish_round": df.get("finish_round"),
            "southpaw": (df[f"{corner}_Stance"] == "Southpaw").astype(int),
            "opp_southpaw": (df[f"{opp}_Stance"] == "Southpaw").astype(int),
        })
        for name, col in STATS.items():
            d[name] = df[f"{corner}_{col}"]
            d[f"opp_{name}"] = df[f"{opp}_{col}"]
        rows.append(d)
    h = pd.concat(rows).sort_values(["fighter", "date"]).reset_index(drop=True)

    # Engineered features from each fighter's history
    h["lost_by_ko"] = ((h["won"] == 0) & (h["finish"] == "KO/TKO")).astype(int)
    prev = h.groupby("fighter")
    h["prev_ko_loss"] = prev["lost_by_ko"].shift(1).fillna(0)
    h["layoff"] = (h["date"] - prev["date"].shift(1)).dt.days
    opp_info = h[["fight_id", "fighter", "prev_ko_loss", "layoff"]].rename(
        columns={"fighter": "opponent", "prev_ko_loss": "opp_prev_ko_loss", "layoff": "opp_layoff"})
    h = h.merge(opp_info, on=["fight_id", "opponent"], how="left")

    p_me, p_opp = implied_prob(h["odds"]), implied_prob(h["opp_odds"])
    h["market_prob"] = p_me / (p_me + p_opp)          # bookmakers' probability without their margin
    return add_features(h)


def add_features(h):
    """Differences between the fighter and his opponent (the model's main inputs)."""
    h = h.copy()
    for s in DIFF_STATS:
        h[f"{s}_diff"] = h[s] - h[f"opp_{s}"]
    win_pct = h["wins"] / (h["wins"] + h["losses"]).replace(0, np.nan)
    opp_win_pct = h["opp_wins"] / (h["opp_wins"] + h["opp_losses"]).replace(0, np.nan)
    h["win_pct_diff"] = win_pct - opp_win_pct
    h["layoff_diff"] = h["layoff"] - h["opp_layoff"]
    return h


def new_model():
    """Logistic regression: simple, fast and explainable (each feature gets a weight)."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=2000, C=0.5))


def train(rows, features):
    data = rows.dropna(subset=["won"])
    if "market_prob" in features:
        data = data.dropna(subset=["market_prob"])
    model = new_model()
    model.fit(data[features], data["won"].astype(int))
    return model


def predict_symmetric(model, rows, features):
    """P(win) for every row, made symmetric with the opponent's row of the same fight."""
    out = rows[["fight_id", "fighter"]].copy()
    out["p_raw"] = model.predict_proba(rows[features])[:, 1]
    total = out.groupby("fight_id")["p_raw"].transform("sum")       # p_me + p_opponent
    out["p"] = (out["p_raw"] + (1 - (total - out["p_raw"]))) / 2
    return out["p"].to_numpy()


def evaluate(rows, split_year=2021):
    """Train on fights before `split_year`, test on the rest. Returns the test rows
    (one per fight) with the predictions of both models and the bookmakers."""
    train_rows = rows[(rows["date"].dt.year < split_year) & rows["won"].notna()]
    test_rows = rows[(rows["date"].dt.year >= split_year) & rows["won"].notna()].copy()

    data_model = train(train_rows, DATA_FEATURES)
    odds_model = train(train_rows, ODDS_FEATURES)
    test_rows["p_data"] = predict_symmetric(data_model, test_rows, DATA_FEATURES)
    has_odds = test_rows["market_prob"].notna()
    test_rows["p_odds_model"] = np.nan
    test_rows.loc[has_odds, "p_odds_model"] = predict_symmetric(
        odds_model, test_rows[has_odds], ODDS_FEATURES)
    return test_rows.drop_duplicates("fight_id").copy()


def scores(test, prob_col, mask=None):
    """Accuracy and log loss of one set of probabilities."""
    t = test if mask is None else test[mask]
    t = t.dropna(subset=[prob_col])
    y, p = t["won"].astype(int), t[prob_col].clip(1e-6, 1 - 1e-6)
    return {"fights": len(t), "accuracy": accuracy_score(y, p > 0.5), "log_loss": log_loss(y, p, labels=[0, 1])}


def bet_profit(odds, won, stake=10):
    odds = np.asarray(odds, dtype=float)
    payout = np.where(odds > 0, stake * odds / 100, stake * 100 / -odds)
    return np.where(np.asarray(won) == 1, payout, -stake)


def value_bets(test, prob_col="p_odds_model", edge=0.05):
    """Bet €10 on a fighter only when the model sees at least `edge` more probability than the
    bookmakers. Both sides of each fight are considered."""
    both = test.copy()
    other = test.copy()
    other["p_model"] = 1 - other[prob_col]
    other["market"] = 1 - other["market_prob"]
    other["bet_odds"] = other["opp_odds"]
    other["bet_won"] = 1 - other["won"]
    other["bet_on"], other["bet_against"] = other["opponent"], other["fighter"]
    both["bet_on"], both["bet_against"] = both["fighter"], both["opponent"]
    both["p_model"] = both[prob_col]
    both["market"] = both["market_prob"]
    both["bet_odds"] = both["odds"]
    both["bet_won"] = both["won"]
    bets = pd.concat([both, other]).dropna(subset=["p_model", "market", "bet_odds"])
    bets["edge"] = bets["p_model"] - bets["market"]          # how much more the model believes in him
    bets = bets[bets["edge"] >= edge].copy()
    bets["profit"] = bet_profit(bets["bet_odds"], bets["bet_won"])
    return bets


def explain(model, row, features):
    """Contribution of each feature group to the prediction for ONE row (positive = helps the
    fighter of that row). For logistic regression: weight x standardised value."""
    imputer, scaler, lr = model.named_steps.values()
    x = scaler.transform(imputer.transform(row[features]))[0]
    contrib = pd.Series(lr.coef_[0] * x, index=features)
    groups = {g: contrib[[f for f in fs if f in features]].sum()
              for g, fs in FEATURE_GROUPS.items() if any(f in features for f in fs)}
    return pd.Series(groups).sort_values()


def snapshot(rows, name, on_date):
    """A fighter's numbers AFTER his last fight in the data, ready for a new (hypothetical) fight."""
    r = rows[(rows["fighter"] == name) & rows["won"].notna()].sort_values("date").iloc[-1]
    won = bool(r["won"])
    s = {k: r[k] for k in STATS}
    s["age"] = r["age"] + (on_date - r["date"]).days / 365.25 if pd.notna(r["age"]) else np.nan
    s["wins"] = np.nan_to_num(r["wins"]) + won
    s["losses"] = np.nan_to_num(r["losses"]) + (not won)
    s["win_streak"] = np.nan_to_num(r["win_streak"]) + 1 if won else 0
    s["lose_streak"] = 0 if won else np.nan_to_num(r["lose_streak"]) + 1
    s["rounds"] = np.nan_to_num(r["rounds"]) + np.nan_to_num(r["finish_round"])
    s["wins_ko"] = np.nan_to_num(r["wins_ko"]) + (won and r["finish"] == "KO/TKO")
    s["wins_sub"] = np.nan_to_num(r["wins_sub"]) + (won and r["finish"] == "SUB")
    s["odds"] = np.nan
    s["southpaw"] = r["southpaw"]
    s["prev_ko_loss"] = float((not won) and r["finish"] == "KO/TKO")
    s["layoff"] = (on_date - r["date"]).days
    return s


def matchup_rows(rows, name_a, name_b, on_date):
    """Two rows (A's view and B's view) for a fight that has not happened in the data."""
    a, b = snapshot(rows, name_a, on_date), snapshot(rows, name_b, on_date)
    out = []
    for fid_side, (me, opp, me_name, opp_name) in enumerate([(a, b, name_a, name_b), (b, a, name_b, name_a)]):
        r = {"fight_id": -1, "fighter": me_name, "opponent": opp_name}
        for k in STATS:
            r[k] = me[k]
            r[f"opp_{k}"] = opp[k]
        r.update({"southpaw": me["southpaw"], "opp_southpaw": opp["southpaw"],
                  "prev_ko_loss": me["prev_ko_loss"], "opp_prev_ko_loss": opp["prev_ko_loss"],
                  "layoff": me["layoff"], "opp_layoff": opp["layoff"], "market_prob": np.nan})
        out.append(r)
    return add_features(pd.DataFrame(out))
