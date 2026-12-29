"""Synthetic E-Commerce Product Dataset Generator.

Generates a realistic Amazon-style e-commerce dataset (~1,500 rows) with:
- Multiple product categories and realistic price/discount/rating distributions
- Customer reviews containing URLs, HTML artifacts, and promotional noise (for Task 3)
- Intentional duplicate product IDs (for Task 4 deduplication)
- Realistic anomalies: database errors, premium products, viral products,
  suspicious discounts, and commercial opportunities (for Task 5)
"""

from pathlib import Path
import numpy as np
import pandas as pd


CATEGORIES = {
    "Electronics": {"price_mean": 2800, "price_std": 2200, "rating_base": 4.05, "disc_mean": 38},
    "Computers&Accessories": {"price_mean": 1600, "price_std": 1400, "rating_base": 4.15, "disc_mean": 42},
    "Home&Kitchen": {"price_mean": 1200, "price_std": 950, "rating_base": 4.00, "disc_mean": 45},
    "OfficeProducts": {"price_mean": 650, "price_std": 450, "rating_base": 4.20, "disc_mean": 30},
    "MusicalInstruments": {"price_mean": 3400, "price_std": 2500, "rating_base": 4.25, "disc_mean": 28},
    "HomeImprovement": {"price_mean": 900, "price_std": 700, "rating_base": 3.95, "disc_mean": 40},
    "Toys&Games": {"price_mean": 550, "price_std": 400, "rating_base": 4.10, "disc_mean": 35},
    "Health&PersonalCare": {"price_mean": 750, "price_std": 550, "rating_base": 3.90, "disc_mean": 33},
}

PRODUCT_TEMPLATES = {
    "Electronics": ["Wireless Earbuds", "Bluetooth Speaker", "Smart Watch", "USB-C Fast Charger", "Noise Cancelling Headphones", "4K HDMI Cable", "Power Bank 20000mAh"],
    "Computers&Accessories": ["Mechanical Keyboard", "Wireless Mouse", "Laptop Stand", "USB Hub 7-Port", "SSD 1TB External", "Webcam 1080p", "Gaming Mousepad"],
    "Home&Kitchen": ["Electric Kettle", "Air Fryer 4L", "Stainless Water Bottle", "Non-Stick Pan", "Coffee Grinder", "LED Desk Lamp", "Vacuum Flask"],
    "OfficeProducts": ["Ergonomic Pen Set", "Desk Organizer", "A4 Notebook Pack", "Whiteboard Markers", "Monitor Riser", "Paper Shredder", "Sticky Notes Bundle"],
    "MusicalInstruments": ["Acoustic Guitar Capo", "Studio Condenser Mic", "Digital Metronome", "Keyboard Sustain Pedal", "Guitar Strings Pack", "Audio Interface", "Ukulele 21-inch"],
    "HomeImprovement": ["Cordless Screwdriver", "LED Strip Lights", "Smart Plug WiFi", "Digital Multimeter", "Heavy Duty Tape", "Wall Shelf Brackets", "Motion Sensor Light"],
    "Toys&Games": ["Magnetic Building Tiles", "Wooden Chess Set", "RC Stunt Car", "Puzzle 1000 Pieces", "Card Game Family", "STEM Robot Kit", "Plush Teddy"],
    "Health&PersonalCare": ["Electric Toothbrush", "Digital Thermometer", "Hair Dryer Ionic", "Massage Gun Mini", "Beard Trimmer", "Essential Oil Diffuser", "BP Monitor"],
}

POSITIVE_REVIEWS = [
    "Absolutely love this product! Build quality is sturdy, works as advertised, and great value for money.",
    "Exceeded my expectations. Fast delivery, sleek design, and performance is super reliable.",
    "Best purchase this month! Easy to use, durable, and worth every rupee. Highly recommended.",
    "Fantastic quality and very comfortable to use daily. Battery life and finish are impressive.",
    "Awesome product, works smoothly right out of the box. Very happy with the discount too!",
]

NEUTRAL_REVIEWS = [
    "It is okay for the price. Does the basic job, nothing extraordinary but no major complaints either.",
    "Average quality. Packaging was fine and it works as expected, though materials feel slightly plastic.",
    "Decent product for occasional use. Delivery took a bit longer, performance is acceptable.",
    "Meets basic requirements. Not the best I have used, not the worst. Fair for the discounted rate.",
    "Works fine so far. Instructions could be clearer, overall an average experience.",
]

NEGATIVE_REVIEWS = [
    "Very disappointed. Stopped working after two weeks and customer support was unhelpful.",
    "Poor build quality, feels cheap and flimsy. Definitely not worth the price even with discount.",
    "Terrible experience! Item arrived damaged, heating up badly, and return process is frustrating.",
    "Waste of money. Does not match the description at all, battery drains rapidly and lags.",
    "Defective piece received. Very noisy, low durability, and misleading product photos.",
]

NOISE_SNIPPETS = [
    " Check out https://promo-deals.example.com/ref=123 for more!",
    " Visit www.shop-review-hub.org/item?id=99 <br><br>",
    " [Verified Purchase] ### CLICK HERE http://bit.ly/3xFakeUrl ",
    " <div>Sent from my mobile app</div> &amp; rated today!! ",
    " Follow us @deals_daily https://t.co/xyz123 ",
]


def generate_ecommerce_dataset(
    output_path: str | Path = "data/ecommerce_products.csv",
    n_unique_products: int = 1420,
    n_duplicates: int = 80,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic e-commerce dataset and save it to CSV."""
    rng = np.random.default_rng(seed)
    categories = list(CATEGORIES.keys())
    cat_weights = np.array([0.22, 0.20, 0.18, 0.10, 0.06, 0.09, 0.08, 0.07])

    rows = []
    for i in range(n_unique_products):
        cat = rng.choice(categories, p=cat_weights)
        cfg = CATEGORIES[cat]
        prod_id = f"B0{100000 + i:06d}"
        base_name = rng.choice(PRODUCT_TEMPLATES[cat])
        brand = rng.choice(["Apex", "NovaTech", "Zenith", "PrimeGear", "EcoHome", "Velo", "Lumina", "ProCraft"])
        product_name = f"{brand} {base_name} Series-{rng.integers(1, 9)}"

        actual_price = np.round(np.clip(rng.normal(cfg["price_mean"], cfg["price_std"]), 120, 25000), 2)
        discount_pct = int(np.clip(rng.normal(cfg["disc_mean"], 16), 0, 82))
        discounted_price = np.round(actual_price * (1.0 - discount_pct / 100.0), 2)

        # Popularity (log-normal rating count)
        rating_count = int(np.clip(np.exp(rng.normal(5.5, 1.8)), 5, 45000))

        # Rating influenced slightly by category base, log(rating_count), price tier, and subtle discount curve
        log_rc = np.log1p(rating_count)
        disc_effect = -0.003 * max(0, discount_pct - 55) + 0.0015 * min(discount_pct, 35)
        price_effect = 0.04 * np.log1p(actual_price / 500.0)
        noise = rng.normal(0, 0.34)
        rating = float(np.round(np.clip(cfg["rating_base"] + 0.03 * (log_rc - 5.5) + disc_effect + price_effect + noise, 1.5, 5.0), 1))

        # Review sentiment aligned mostly with rating, with ~12% mismatch for Task 3 insight
        mismatch = rng.random() < 0.12
        if (rating >= 4.0 and not mismatch) or (rating < 3.0 and mismatch):
            rev_text = rng.choice(POSITIVE_REVIEWS)
            rev_title = rng.choice(["Great product!", "Worth buying", "Impressive quality", "Value for money"])
        elif (rating < 3.2 and not mismatch) or (rating >= 4.2 and mismatch):
            rev_text = rng.choice(NEGATIVE_REVIEWS)
            rev_title = rng.choice(["Disappointed", "Not recommended", "Poor quality", "Waste of money"])
        else:
            rev_text = rng.choice(NEUTRAL_REVIEWS)
            rev_title = rng.choice(["Okay product", "Average", "Good for the price", "Decent"])

        # Inject URLs / HTML / noise into ~45% of reviews
        if rng.random() < 0.45:
            rev_text = rev_text + rng.choice(NOISE_SNIPPETS)

        rows.append({
            "product_id": prod_id,
            "product_name": product_name,
            "category": cat,
            "discounted_price": discounted_price,
            "actual_price": actual_price,
            "discount_percentage": discount_pct,
            "rating": rating,
            "rating_count": rating_count,
            "about_product": f"{product_name} designed for {cat.replace('&', ' & ')} users with durable build and warranty.",
            "review_id": f"R{rng.integers(1000000, 9999999)}",
            "review_title": rev_title,
            "review_content": rev_text,
        })

    df = pd.DataFrame(rows)

    # Inject realistic anomalies for Task 5 (Anomaly & Outlier Detection)
    # 1. Database errors: discounted_price > actual_price (8 rows)
    err_idx = rng.choice(df.index, size=8, replace=False)
    df.loc[err_idx, "discounted_price"] = df.loc[err_idx, "actual_price"] * rng.uniform(1.15, 1.6, size=8)
    df.loc[err_idx, "discounted_price"] = df.loc[err_idx, "discounted_price"].round(2)

    # 2. Premium flagship products (10 rows)
    prem_idx = rng.choice(df.index.difference(err_idx), size=10, replace=False)
    df.loc[prem_idx, "actual_price"] = rng.uniform(35000, 75000, size=10).round(2)
    df.loc[prem_idx, "discount_percentage"] = rng.integers(5, 18, size=10)
    df.loc[prem_idx, "discounted_price"] = (df.loc[prem_idx, "actual_price"] * (1 - df.loc[prem_idx, "discount_percentage"] / 100)).round(2)
    df.loc[prem_idx, "rating"] = rng.uniform(4.5, 4.9, size=10).round(1)

    # 3. Unusually popular viral products (10 rows)
    used = np.union1d(err_idx, prem_idx)
    pop_idx = rng.choice(df.index.difference(used), size=10, replace=False)
    df.loc[pop_idx, "rating_count"] = rng.integers(85000, 220000, size=10)
    df.loc[pop_idx, "rating"] = rng.uniform(4.3, 4.8, size=10).round(1)

    # 4. Suspicious discounts: extreme discount (85-95%) with low rating (10 rows)
    used = np.union1d(used, pop_idx)
    susp_idx = rng.choice(df.index.difference(used), size=10, replace=False)
    df.loc[susp_idx, "discount_percentage"] = rng.integers(85, 95, size=10)
    df.loc[susp_idx, "discounted_price"] = (df.loc[susp_idx, "actual_price"] * (1 - df.loc[susp_idx, "discount_percentage"] / 100)).round(2)
    df.loc[susp_idx, "rating"] = rng.uniform(1.6, 2.5, size=10).round(1)
    df.loc[susp_idx, "review_content"] = "Terrible quality! Huge fake discount on an inflated MRP. Waste of money. http://spam.link"

    # 5. Commercial opportunities: hidden gems (high rating, low review count, moderate price) (12 rows)
    used = np.union1d(used, susp_idx)
    opp_idx = rng.choice(df.index.difference(used), size=12, replace=False)
    df.loc[opp_idx, "rating"] = rng.uniform(4.7, 5.0, size=12).round(1)
    df.loc[opp_idx, "rating_count"] = rng.integers(8, 35, size=12)
    df.loc[opp_idx, "discount_percentage"] = rng.integers(15, 30, size=12)

    # Add intentional duplicate product_id rows for Task 4 deduplication
    dup_sample = df.sample(n=n_duplicates, random_state=seed).copy()
    dup_sample["review_id"] = [f"R{rng.integers(1000000, 9999999)}" for _ in range(n_duplicates)]
    df = pd.concat([df, dup_sample], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    generated = generate_ecommerce_dataset()
    print(f"Generated dataset with {len(generated)} rows and {generated['product_id'].nunique()} unique product IDs.")
