"""Where an area's data comes from: the Tasking Manager AOI, OpenAerialMap images and tiles, OSM trees.

Every function takes ``fetch(url, data=None) -> bytes`` so tests run offline; ``http_fetch`` is the real one.
"""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import PurePosixPath

import geopandas as gpd
import shapely
from shapely.geometry import shape

Fetch = Callable[..., bytes]

TM_API = "https://tasking-manager-production-api.hotosm.org/api/v2"
OAM_META = "https://api.openaerialmap.org/meta"
OAM_TILES = "https://tiles.openaerialmap.org"
OVERPASS = "https://overpass-api.de/api/interpreter"
USER_AGENT = "fair-trees-transfer-study"
TIMEOUT_S = 120
RETRIES = 3


def http_fetch(url: str, data: bytes | None = None) -> bytes:
    """GET (POST with ``data``) with a 120 s timeout; 3 tries with backoff, none for a client error."""
    request = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code < 500 and error.code != 429 or attempt == RETRIES - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == RETRIES - 1:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def tm_aoi(project: int, fetch: Fetch) -> shapely.Geometry:
    """A Tasking Manager project's area of interest (EPSG:4326)."""
    geojson = json.loads(fetch(f"{TM_API}/projects/{project}/queries/aoi/?as_file=false"))
    return shape(geojson.get("geometry", geojson))


def oam_images(bbox: tuple[float, float, float, float], fetch: Fetch) -> list[dict]:
    """OpenAerialMap images whose footprint meets ``bbox`` (west, south, east, north)."""
    url = f"{OAM_META}?bbox={','.join(str(v) for v in bbox)}&limit=200"
    return json.loads(fetch(url))["results"]


def tms_url(image: dict) -> str:
    """The image's tile template, from its ``uuid`` (``.../<folder>/<n>/<file_id>.tif``)."""
    path = PurePosixPath(urllib.parse.urlparse(image["uuid"]).path)
    folder, n, file_id = path.parent.parent.name, path.parent.name, path.stem
    return f"{OAM_TILES}/{folder}/{n}/{file_id}/{{z}}/{{x}}/{{y}}.png"


def osm_trees(aoi: shapely.Geometry, fetch: Fetch) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, str]:
    """OSM trees (points) and tree groups (closed ways) in the AOI, clipped to it, and the OSM data time.

    Both frames have ``osm_id``, ``tags`` (a JSON string) and ``geometry`` (EPSG:4326). An open way is not an
    area and is left out.
    """
    west, south, east, north = aoi.bounds
    box = f"({south},{west},{north},{east})"
    query = f"[out:json][timeout:120];(node[natural=tree]{box};way[natural=tree_group]{box};);out geom;"
    response = json.loads(fetch(OVERPASS, urllib.parse.urlencode({"data": query}).encode()))
    points, areas = [], []
    for element in response["elements"]:
        row = {"osm_id": element["id"], "tags": json.dumps(element.get("tags", {}), sort_keys=True)}
        if element["type"] == "node":
            points.append({**row, "geometry": shapely.Point(element["lon"], element["lat"])})
        elif element["type"] == "way":
            ring = [(p["lon"], p["lat"]) for p in element.get("geometry", [])]
            if len(ring) >= 4 and ring[0] == ring[-1]:
                areas.append({**row, "geometry": shapely.Polygon(ring)})
    trees = gpd.GeoDataFrame(
        points, columns=["osm_id", "tags", "geometry"], geometry="geometry", crs="EPSG:4326"
    )
    groups = gpd.GeoDataFrame(
        areas, columns=["osm_id", "tags", "geometry"], geometry="geometry", crs="EPSG:4326"
    )
    trees = trees[trees.geometry.within(aoi)].reset_index(drop=True)
    groups = groups.assign(geometry=groups.geometry.intersection(aoi))
    groups = groups[~groups.geometry.is_empty].reset_index(drop=True)
    return trees, groups, response["osm3s"]["timestamp_osm_base"]
