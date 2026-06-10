# 🗺️ US City Demographics — GIS Analysis

A geospatial data analysis project exploring population density patterns and spatial
clustering across 75 major US cities, built with GeoPandas, Folium, Shapely, and scikit-learn.

---

## 📊 What This Project Does

| Technique | Description |
|---|---|
| **Choropleth Mapping** | Visualizes population density (people/sq mi) per city using a continuous colour scale |
| **DBSCAN Clustering** | Groups geographically proximate cities into metro regions (ε = 300 km) |
| **Proximity Analysis** | Computes each city's distance to its nearest large metro (population ≥ 1M) |
| **Interactive Map** | Layered Folium/Leaflet HTML map with popups, tooltips, and layer toggle |

---

## 🔑 Key Findings

- **75 cities** analysed covering **56M+ residents**
- **9 distinct metro clusters** identified (Northeast Corridor, Southern California, Texas Triangle, etc.)
- **23 isolated cities** not captured in any cluster — mostly Great Plains and Mountain West
- Most dense city: **New York** at 27,551 people/sq mi
- Average distance to nearest large metro: **~359 miles**

---

## 🛠️ Stack

```
geopandas      — GeoDataFrame operations, CRS projection (EPSG:4326 → EPSG:3857)
shapely        — Point geometry construction
folium         — Interactive Leaflet.js map generation
scikit-learn   — DBSCAN spatial clustering
matplotlib     — Static dual-panel figure export
pandas/numpy   — Data wrangling
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/you/us-city-gis-analysis
cd us-city-gis-analysis
pip install -r requirements.txt
python analysis.py
```

Outputs land in `outputs/` and `maps/`:

```
outputs/
  static_analysis.png     ← dual-panel static figure (density + clusters)
  cities_analysis.csv     ← enriched dataset with density, cluster, proximity cols
maps/
  us_cities_gis.html      ← interactive map (open in any browser)
```

---

## 🗂️ Project Structure

```
.
├── analysis.py              # Main analysis script
├── README.md
├── requirements.txt
├── outputs/
│   ├── static_analysis.png
│   └── cities_analysis.csv
└── maps/
    └── us_cities_gis.html
```

---

## 🧠 Technical Notes

**Coordinate Reference Systems**  
All distance calculations are performed in EPSG:3857 (Web Mercator, metres) to avoid
distortion from degree-based distance at varying latitudes. Visualisations reproject
back to EPSG:4326 (WGS84, lat/lng) for display.

**DBSCAN Parameters**  
`eps=300_000` metres (~186 miles) and `min_samples=3` were chosen to reflect realistic
commuter-shed definitions. Cities labelled `-1` are spatial outliers with no neighbours
within the threshold — consistent with sparse inland metros.

**Proximity Analysis**  
For each city, the script finds the nearest city with population ≥ 1,000,000 (excluding
itself), measuring Euclidean distance in projected metres then converting to miles.

---

## 📄 License

MIT
