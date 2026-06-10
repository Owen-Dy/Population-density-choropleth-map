"""
US City Demographics — GIS Portfolio Analysis
=============================================
Techniques demonstrated:
  1. Spatial data wrangling with GeoPandas (built-in naturalearth + synthetic census data)
  2. Choropleth mapping with Folium (population density)
  3. Spatial clustering via DBSCAN on city coordinates (Shapely + sklearn)
  4. Proximity analysis — nearest large metro within threshold distance
  5. Exportable HTML interactive map
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import geopandas as gpd
import folium
from folium import plugins
from shapely.geometry import Point
from sklearn.cluster import DBSCAN
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import FancyBboxPatch
import json, os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')  
# Dynamically get the current user's home directory
home_dir = os.path.expanduser("~") 

# Define new paths relative to the home directory
BASE_DIR = os.path.join(home_dir, "gis_portfolio")
OUT = os.path.join(BASE_DIR, "outputs")
MAPS = os.path.join(BASE_DIR, "maps")

# Create the directories if they don't exist
os.makedirs(OUT, exist_ok=True)
os.makedirs(MAPS, exist_ok=True)

print(f"Project Root: {BASE_DIR}")# Realistic US city data (major + mid-size cities, census-aligned figures)
cities_data = {
    "city": [
        "New York", "Los Angeles", "Chicago", "Houston", "Phoenix",
        "Philadelphia", "San Antonio", "San Diego", "Dallas", "San Jose",
        "Austin", "Jacksonville", "Fort Worth", "Columbus", "Charlotte",
        "Indianapolis", "San Francisco", "Seattle", "Denver", "Nashville",
        "Oklahoma City", "El Paso", "Washington DC", "Las Vegas", "Louisville",
        "Memphis", "Portland", "Baltimore", "Milwaukee", "Albuquerque",
        "Tucson", "Fresno", "Mesa", "Kansas City", "Atlanta",
        "Omaha", "Colorado Springs", "Raleigh", "Long Beach", "Virginia Beach",
        "Minneapolis", "Tampa", "New Orleans", "Cleveland", "Bakersfield",
        "Aurora", "Anaheim", "Santa Ana", "Corpus Christi", "Riverside",
        "St. Louis", "Pittsburgh", "Cincinnati", "Miami", "Boston",
        "Detroit", "Salt Lake City", "Providence", "Richmond", "Hartford",
        "Buffalo", "Birmingham", "Rochester", "Spokane", "Des Moines",
        "Baton Rouge", "Modesto", "Little Rock", "Akron", "Madison",
        "Tacoma", "Garland", "Scottsdale", "Durham", "Irving",
    ],
    "state": [
        "NY","CA","IL","TX","AZ","PA","TX","CA","TX","CA",
        "TX","FL","TX","OH","NC","IN","CA","WA","CO","TN",
        "OK","TX","DC","NV","KY","TN","OR","MD","WI","NM",
        "AZ","CA","AZ","MO","GA","NE","CO","NC","CA","VA",
        "MN","FL","LA","OH","CA","CO","CA","CA","TX","CA",
        "MO","PA","OH","FL","MA","MI","UT","RI","VA","CT",
        "NY","AL","NY","WA","IA","LA","CA","AR","OH","WI",
        "WA","TX","AZ","NC","TX",
    ],
    "lat": [
        40.7128, 34.0522, 41.8781, 29.7604, 33.4484,
        39.9526, 29.4241, 32.7157, 32.7767, 37.3382,
        30.2672, 30.3322, 32.7555, 39.9612, 35.2271,
        39.7684, 37.7749, 47.6062, 39.7392, 36.1627,
        35.4676, 31.7619, 38.9072, 36.1699, 38.2527,
        35.1495, 45.5231, 39.2904, 43.0389, 35.0844,
        32.2226, 36.7378, 33.4152, 39.0997, 33.7490,
        41.2565, 38.8339, 35.7796, 33.7701, 36.8529,
        44.9778, 27.9506, 29.9511, 41.4993, 35.3733,
        39.7294, 33.8366, 33.7455, 27.8006, 33.9533,
        38.6270, 40.4406, 39.1031, 25.7617, 42.3601,
        42.3314, 40.7608, 41.8240, 37.5407, 41.7658,
        42.8865, 33.5207, 43.1566, 47.6588, 41.5868,
        30.4515, 37.6391, 34.7465, 41.0814, 43.0731,
        47.2529, 32.9126, 33.4942, 35.9940, 32.8140,
    ],
    "lng": [
        -74.0060,-118.2437,-87.6298,-95.3698,-112.0740,
        -75.1652,-98.4936,-117.1611,-96.7970,-121.8863,
        -97.7431,-81.6557,-97.3308,-82.9988,-80.8431,
        -86.1581,-122.4194,-122.3321,-104.9903,-86.7816,
        -97.5164,-106.4850,-77.0369,-115.1398,-85.7585,
        -90.0490,-122.6750,-76.6122,-87.9065,-106.6504,
        -110.9747,-119.7871,-111.8315,-94.5786,-84.3880,
        -95.9345,-104.8214,-78.6382,-118.1937,-76.0132,
        -93.2650,-82.4572,-90.0715,-81.6944,-119.0187,
        -104.8319,-117.9143,-117.8677,-97.3964,-117.3961,
        -90.1994,-79.9959,-84.5120,-80.1918,-71.0589,
        -83.0458,-111.8910,-71.4128,-77.4360,-72.6851,
        -78.8784,-86.8025,-77.6088,-117.4260,-93.6208,
        -91.1871,-120.9969,-92.2896,-81.5190,-89.4012,
        -122.4443,-96.6389,-111.9261,-78.8986,-96.9489,
    ],
    "population": [
        8336817,3979576,2693976,2320268,1608139,
        1584064,1434625,1386932,1304379,1035317,
        978908,949611,918915,905748,885708,
        887642,881549,753675,715522,689447,
        681054,678815,689545,651319,633045,
        651073,652503,585708,577222,564559,
        542629,542107,504258,495327,498715,
        486051,478961,467665,466742,459470,
        429606,399700,390144,381009,403455,
        386261,346824,332318,326554,331360,
        300576,302971,309317,442241,692600,
        639111,200544,179883,230435,122587,
        278349,212237,211328,228989,214133,
        227470,218464,202591,190469,269196,
        219346,239928,241361,274291,239798,
    ],
    "area_sq_mi": [
        302.6,502.7,227.6,669.9,517.9,
        141.7,460.9,372.1,340.5,176.5,
        271.8,874.3,339.8,217.2,297.7,
        368.2,46.9,83.8,153.3,526.2,
        607.0,255.3,68.3,135.9,325.7,
        315.1,145.4,92.1,96.2,187.7,
        226.0,112.1,128.3,315.6,134.0,
        130.2,194.3,147.6,50.0,248.3,
        54.0,175.0,169.4,77.7,142.2,
        154.2,50.0,27.1,160.6,81.3,
        61.9,58.3,79.6,36.0,48.4,
        138.8,110.0,18.5,59.8,17.3,
        40.6,148.5,35.8,57.4,90.6,
        176.2,44.1,116.2,62.4,68.7,
        62.3,57.0,184.9,107.4,67.8,
    ],
}

df = pd.DataFrame(cities_data)
df["pop_density"] = (df["population"] / df["area_sq_mi"]).round(0)
df["geometry"] = df.apply(lambda r: Point(r["lng"], r["lat"]), axis=1)

gdf = gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:4326")
print(f"   {len(gdf)} cities loaded")

# ── 2. SPATIAL CLUSTERING (DBSCAN) ────────────────────────────────────────────
print(" Running DBSCAN spatial clustering...")

# Project to metres for distance-based DBSCAN
gdf_proj = gdf.to_crs("EPSG:3857")
coords = np.array([(g.x, g.y) for g in gdf_proj.geometry])

# 300 km radius, min 3 cities per cluster
eps_m = 300_000
db = DBSCAN(eps=eps_m, min_samples=3, metric="euclidean").fit(coords)
gdf["cluster"] = db.labels_

n_clusters = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
n_noise = (db.labels_ == -1).sum()
print(f"   {n_clusters} metro clusters found, {n_noise} isolated cities")

# ── 3. PROXIMITY ANALYSIS — nearest large metro (pop > 1M) ───────────────────
print(" Computing nearest large metro distances...")

large_metros = gdf[gdf["population"] >= 1_000_000].copy()
gdf_proj2 = gdf.to_crs("EPSG:3857")
metro_proj = large_metros.to_crs("EPSG:3857")

def nearest_metro_dist(row):
    candidates = metro_proj[metro_proj["city"] != row["city"]]
    if len(candidates) == 0:
        return np.nan, ""
    dists = candidates.geometry.distance(row.geometry)
    idx = dists.idxmin()
    return round(dists[idx] / 1609.34, 1), candidates.loc[idx, "city"]

gdf_proj2["nearest_metro_mi"] = None
gdf_proj2["nearest_metro_name"] = None
for i, row in gdf_proj2.iterrows():
    d, name = nearest_metro_dist(row)
    gdf_proj2.at[i, "nearest_metro_mi"] = d
    gdf_proj2.at[i, "nearest_metro_name"] = name

gdf["nearest_metro_mi"] = gdf_proj2["nearest_metro_mi"].values
gdf["nearest_metro_name"] = gdf_proj2["nearest_metro_name"].values

# ── 4. STATIC CHOROPLETH + CLUSTER MAP ───────────────────────────────────────
print(" Generating static figures...")

# Colour palette for clusters
CLUSTER_COLORS = [
    "#E63946","#2196F3","#4CAF50","#FF9800","#9C27B0",
    "#00BCD4","#F44336","#8BC34A","#3F51B5","#FF5722",
    "#795548","#607D8B","#E91E63","#009688"
]

def cluster_color(c):
    if c == -1:
        return "#AAAAAA"
    return CLUSTER_COLORS[c % len(CLUSTER_COLORS)]

fig, axes = plt.subplots(1, 2, figsize=(18, 8), facecolor="#0F1117")

# ── Panel A: Population Density Choropleth ──
ax1 = axes[0]
ax1.set_facecolor("#0F1117")

sizes = np.interp(gdf["pop_density"], (gdf["pop_density"].min(), gdf["pop_density"].max()), (30, 600))
sc1 = ax1.scatter(
    gdf["lng"], gdf["lat"],
    s=sizes,
    c=gdf["pop_density"],
    cmap="YlOrRd",
    alpha=0.85,
    edgecolors="white",
    linewidths=0.4,
    zorder=3
)
# Annotate top 10 dense cities
top10 = gdf.nlargest(10, "pop_density")
for _, row in top10.iterrows():
    ax1.annotate(
        row["city"],
        (row["lng"], row["lat"]),
        xytext=(5, 5), textcoords="offset points",
        fontsize=6.5, color="white", alpha=0.9,
        fontfamily="monospace"
    )

cbar1 = plt.colorbar(sc1, ax=ax1, fraction=0.03, pad=0.02)
cbar1.set_label("Population Density (per sq mi)", color="white", fontsize=9)
cbar1.ax.yaxis.set_tick_params(color="white")
plt.setp(cbar1.ax.yaxis.get_ticklabels(), color="white", fontsize=8)

ax1.set_xlim(-130, -60); ax1.set_ylim(23, 52)
ax1.set_title("Population Density by City", color="white", fontsize=13, pad=12, fontweight="bold")
ax1.set_xlabel("Longitude", color="#AAAAAA", fontsize=8)
ax1.set_ylabel("Latitude", color="#AAAAAA", fontsize=8)
ax1.tick_params(colors="#AAAAAA", labelsize=7)
for spine in ax1.spines.values():
    spine.set_edgecolor("#333333")

# ── Panel B: DBSCAN Cluster Map ──
ax2 = axes[1]
ax2.set_facecolor("#0F1117")

for _, row in gdf.iterrows():
    c = cluster_color(row["cluster"])
    ax2.scatter(row["lng"], row["lat"],
                s=np.interp(row["population"], (gdf["population"].min(), gdf["population"].max()), (25, 500)),
                color=c, alpha=0.85, edgecolors="white", linewidths=0.3, zorder=3)

# Legend for clusters
unique_clusters = sorted(gdf["cluster"].unique())
for cl in unique_clusters[:8]:
    cities_in = gdf[gdf["cluster"]==cl]["city"].tolist()
    label = f"Cluster {cl}: {', '.join(cities_in[:3])}{'...' if len(cities_in)>3 else ''}"
    if cl == -1:
        label = f"Isolated cities ({n_noise})"
    ax2.scatter([], [], s=60, color=cluster_color(cl), label=label, edgecolors="white", linewidths=0.3)

ax2.legend(fontsize=6, loc="lower left", facecolor="#1A1A2E", edgecolor="#444",
           labelcolor="white", framealpha=0.85, markerscale=1.2)

ax2.set_xlim(-130, -60); ax2.set_ylim(23, 52)
ax2.set_title(f"DBSCAN Spatial Clustering (ε=300 km, {n_clusters} clusters)", color="white", fontsize=13, pad=12, fontweight="bold")
ax2.set_xlabel("Longitude", color="#AAAAAA", fontsize=8)
ax2.tick_params(colors="#AAAAAA", labelsize=7)
for spine in ax2.spines.values():
    spine.set_edgecolor("#333333")

plt.suptitle("US City Demographics — GIS Analysis", color="white", fontsize=16, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(f"{OUT}/static_analysis.png", dpi=180, bbox_inches="tight",
            facecolor="#0F1117", edgecolor="none")
plt.close()
print("   static_analysis.png saved")

# ── 5. INTERACTIVE FOLIUM MAP ─────────────────────────────────────────────────
print(" Building interactive Folium map...")

m = folium.Map(
    location=[38.5, -96],
    zoom_start=4,
    tiles="CartoDB dark_matter",
    prefer_canvas=True
)

# Layer 1: Population Density Choropleth (circle markers)
density_layer = folium.FeatureGroup(name="Population Density", show=True)
density_vals = gdf["pop_density"].values
d_min, d_max = density_vals.min(), density_vals.max()
cmap_density = plt.cm.YlOrRd

for _, row in gdf.iterrows():
    norm_val = (row["pop_density"] - d_min) / (d_max - d_min)
    rgba = cmap_density(norm_val)
    color = mcolors.to_hex(rgba)
    radius = int(np.interp(row["pop_density"], (d_min, d_max), (4, 22)))

    popup_html = f"""
    <div style="font-family:monospace;font-size:13px;min-width:200px">
      <b style="font-size:15px">{row['city']}, {row['state']}</b><br>
      <hr style="margin:4px 0">
       Population: <b>{row['population']:,}</b><br>
       Area: <b>{row['area_sq_mi']:,.0f} sq mi</b><br>
       Density: <b>{row['pop_density']:,.0f}/sq mi</b><br>
       Nearest metro: <b>{row['nearest_metro_name']}</b> ({row['nearest_metro_mi']:.0f} mi)
    </div>
    """
    folium.CircleMarker(
        location=[row["lat"], row["lng"]],
        radius=radius,
        color=color,
        fill=True,
        fill_color=color,
        fill_opacity=0.8,
        weight=0.8,
        popup=folium.Popup(popup_html, max_width=260),
        tooltip=f"{row['city']}: {row['pop_density']:,.0f}/sq mi"
    ).add_to(density_layer)
density_layer.add_to(m)

# Layer 2: DBSCAN Clusters
cluster_layer = folium.FeatureGroup(name="DBSCAN Clusters", show=False)
for _, row in gdf.iterrows():
    c = cluster_color(row["cluster"])
    cluster_label = f"Cluster {row['cluster']}" if row["cluster"] != -1 else "Isolated"
    radius = int(np.interp(row["population"], (gdf["population"].min(), gdf["population"].max()), (5, 20)))
    folium.CircleMarker(
        location=[row["lat"], row["lng"]],
        radius=radius,
        color=c,
        fill=True,
        fill_color=c,
        fill_opacity=0.75,
        weight=0.8,
        tooltip=f"{row['city']} — {cluster_label}"
    ).add_to(cluster_layer)
cluster_layer.add_to(m)

# Layer 3: Large Metro Stars
metro_layer = folium.FeatureGroup(name="Major Metros (1M+)", show=True)
for _, row in large_metros.iterrows():
    folium.Marker(
        location=[row["lat"], row["lng"]],
        icon=folium.DivIcon(html=f"""
            <div style="font-size:18px;color:#FFD700;text-shadow:0 0 6px #000;">★</div>
        """),
        tooltip=f" {row['city']}: {row['population']:,}"
    ).add_to(metro_layer)
metro_layer.add_to(m)

# Minimap + layer control
plugins.MiniMap(toggle_display=True, tile_layer="CartoDB dark_matter").add_to(m)
folium.LayerControl(collapsed=False).add_to(m)

# Title overlay
title_html = """
<div style="
  position: fixed; top: 12px; left: 50%; transform: translateX(-50%);
  z-index: 9999; background: rgba(15,17,23,0.92);
  padding: 10px 24px; border-radius: 8px;
  border: 1px solid #444; color: white;
  font-family: 'Courier New', monospace; text-align: center;
  pointer-events: none;
">
  <span style="font-size:16px;font-weight:bold"> US City Demographics — GIS Analysis</span><br>
  <span style="font-size:11px;color:#aaa">
    Pop. Density Choropleth &nbsp;|&nbsp; DBSCAN Clustering (ε=300km) &nbsp;|&nbsp; {n} cities
  </span>
</div>
""".replace("{n}", str(len(gdf)))

m.get_root().html.add_child(folium.Element(title_html))
map_path = f"{MAPS}/us_cities_gis.html"
m.save(map_path)
print(f"   {map_path} saved")

# ── 6. SUMMARY STATS ─────────────────────────────────────────────────────────
print("\n── ANALYSIS SUMMARY ──────────────────────────────────────────")
print(f"Cities analysed:          {len(gdf)}")
print(f"Total population covered: {gdf['population'].sum():,}")
print(f"Avg population density:   {gdf['pop_density'].mean():,.0f} / sq mi")
print(f"Most dense city:          {gdf.loc[gdf['pop_density'].idxmax(), 'city']} ({gdf['pop_density'].max():,.0f}/sq mi)")
print(f"Largest city by pop:      {gdf.loc[gdf['population'].idxmax(), 'city']} ({gdf['population'].max():,})")
print(f"DBSCAN clusters found:    {n_clusters}")
print(f"Isolated cities:          {n_noise}")
print(f"Avg dist to nearest metro:{gdf['nearest_metro_mi'].mean():.0f} mi")
print("────────────────────────────────────────────────────────────")

# Save clean CSV for GitHub
gdf.drop(columns="geometry").to_csv(f"{OUT}/cities_analysis.csv", index=False)
print(f"\n Done. Outputs in {OUT}/ and {MAPS}/")
