/* Afet Hasar Tespiti ve Rota Planlama Ajanı — GitHub Pages İstemci Motoru */
(function () {
  "use strict";

  const GEO_CENTERS = {
    palu: [-0.8917, 119.8707, "Palu Deprem Bölgesi (Endonezya)"],
    mexico: [19.3910, -99.1636, "Meksika Deprem Bölgesi (CDMX)"],
    kahramanmaras: [37.5753, 36.9228, "Kahramanmaraş Deprem Bölgesi (Türkiye)"],
    hatay: [36.2023, 36.1613, "Hatay / Antakya Deprem Bölgesi (Türkiye)"],
    istanbul: [40.9862, 28.8719, "İstanbul / Marmara Deprem Bölgesi (Türkiye)"],
    izmir: [38.4582, 27.1983, "İzmir / Bayraklı Deprem Bölgesi (Türkiye)"],
    default: [37.5753, 36.9228, "Canlı Afet Müdahale Bölgesi"],
  };

  const PRIORITY_META = {
    CRITICAL: { label: "KRİTİK • ACİL MÜDAHALE", color: "#ef4444", bg: "rgba(239,68,68,0.16)" },
    MEDIUM: { label: "ORTA ÖNCELİK • AZ HASARLI", color: "#f59e0b", bg: "rgba(245,158,11,0.16)" },
    LOW: { label: "DÜŞÜK ÖNCELİK • GÜVENLİ", color: "#22c55e", bg: "rgba(34,197,94,0.16)" },
  };

  const TIER_SHORT = { 1: "Acil Müdahale", 2: "Orta Riskli", 3: "Düşük Riskli" };
  const TIER_STAGE = {
    1: { title: "1. Aşama — Acil Müdahale Hedefleri (Öncelikli)", color: "#ef4444" },
    2: { title: "2. Aşama — Orta Riskli İkincil Kontrol", color: "#f59e0b" },
    3: { title: "3. Aşama — Düşük Riskli Tarama", color: "#4ade80" },
  };

  const state = {
    sourceMode: "preset",
    uploadedFiles: [],
    uploadedBuildings: [],
    uploadedThumbs: {},
    uploadMeta: null,
    customGeo: null,
    selectedRegion: null,
    itineraryMode: "global",
    lastTieredRoute: null,
    lastGlobalRoute: null,
    maps: { map1: null, map2: null, map3: null },
  };

  const $ = (id) => document.getElementById(id);

  function getGeoCenter(regionName) {
    const mode = $("geoMode") ? $("geoMode").value : "auto";
    if (state.sourceMode === "upload") {
      if ((mode === "search" || mode === "manual") && state.customGeo) return state.customGeo;
      if (mode !== "auto" && GEO_CENTERS[mode]) return GEO_CENTERS[mode];
    }
    const lower = String(regionName || "").toLowerCase();
    for (const k of ["palu", "mexico", "kahramanmaras", "hatay", "istanbul", "izmir"]) {
      if (lower.includes(k)) return GEO_CENTERS[k];
    }
    return GEO_CENTERS.default;
  }

  function pixelToLatLon(x, y, cLat, cLon, span = 0.012, size = 1024) {
    const nx = x / size - 0.5;
    const ny = y / size - 0.5;
    return [+(cLat - ny * span).toFixed(6), +(cLon + nx * span).toFixed(6)];
  }

  function dist2D(a, b) {
    return Math.hypot(b[0] - a[0], b[1] - a[1]);
  }

  function buildDistMatrix(pts) {
    const n = pts.length;
    const m = Array.from({ length: n }, () => new Float64Array(n));
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const d = dist2D(pts[i], pts[j]);
        m[i][j] = d;
        m[j][i] = d;
      }
    }
    return m;
  }

  function tourDist(rt, dm, retDepot) {
    if (rt.length < 2) return 0;
    let total = 0;
    for (let k = 0; k < rt.length - 1; k++) total += dm[rt[k]][rt[k + 1]];
    if (retDepot) total += dm[rt[rt.length - 1]][rt[0]];
    return total;
  }

  function riskWeightedNN(dm, risks) {
    const n = dm.length;
    if (n <= 1) return [0];
    const unv = new Set();
    for (let i = 1; i < n; i++) unv.add(i);
    const rt = [0];
    let cur = 0;
    while (unv.size > 0) {
      let best = -1;
      let bestCost = Infinity;
      for (const j of unv) {
        const cost = dm[cur][j] / (Math.max(0, risks[j]) + 1e-6);
        if (cost < bestCost) {
          bestCost = cost;
          best = j;
        }
      }
      rt.push(best);
      unv.delete(best);
      cur = best;
    }
    return rt;
  }

  function twoOpt(route, dm, retDepot) {
    let best = route.slice();
    const n = best.length;
    if (n < 4) return best;
    let bestDist = tourDist(best, dm, retDepot);
    let improved = true;
    let iter = 0;
    while (improved && iter < 400) {
      improved = false;
      iter++;
      for (let i = 1; i < n - 1; i++) {
        for (let k = i + 1; k < n; k++) {
          const cand = best.slice(0, i).concat(best.slice(i, k + 1).reverse(), best.slice(k + 1));
          const cd = tourDist(cand, dm, retDepot);
          if (cd + 1e-9 < bestDist) {
            best = cand;
            bestDist = cd;
            improved = true;
            break;
          }
        }
        if (improved) break;
      }
    }
    return best;
  }

  function orOpt(route, dm, retDepot) {
    let best = route.slice();
    const n = best.length;
    if (n < 4 || n > 85) return best;
    let bestDist = tourDist(best, dm, retDepot);
    let improved = true;
    let iter = 0;
    while (improved && iter < 250) {
      improved = false;
      iter++;
      for (const sl of [1, 2]) {
        if (n <= sl + 2) continue;
        for (let i = 1; i <= n - sl; i++) {
          const seg = best.slice(i, i + sl);
          const rem = best.slice(0, i).concat(best.slice(i + sl));
          for (let pos = 1; pos <= rem.length; pos++) {
            if (pos === i) continue;
            const cand = rem.slice(0, pos).concat(seg, rem.slice(pos));
            const cd = tourDist(cand, dm, retDepot);
            if (cd + 1e-9 < bestDist) {
              best = cand;
              bestDist = cd;
              improved = true;
              break;
            }
          }
          if (improved) break;
        }
        if (improved) break;
      }
    }
    return best;
  }

  function prioritizeBuildings(rawList, probThresh, lowRho, critRho) {
    if (!rawList.length) return { scored: [], regions: [] };
    const areas = rawList.map((b) => Math.max(0, Number(b.area_px) || 0));
    const minA = Math.min(...areas);
    const maxA = Math.max(...areas);

    const scored = rawList.map((b) => {
      const p = Math.min(1, Math.max(0, Number(b.damage_prob) || 0));
      const a = Math.max(0, Number(b.area_px) || 0);
      const aNorm = maxA > minA ? (a - minA) / (maxA - minA) : 0.5;
      const risk = +(0.75 * p + 0.25 * aNorm).toFixed(4);
      const regionId = String(b.scene_id || b.disaster_name || "bolge_1");
      return {
        ...b,
        damage_prob: +p.toFixed(4),
        area_norm: +aNorm.toFixed(4),
        risk_score: risk,
        is_intervention_candidate: p >= probThresh,
        region_id: regionId,
      };
    });

    const byRegion = new Map();
    for (const b of scored) {
      if (!byRegion.has(b.region_id)) byRegion.set(b.region_id, []);
      byRegion.get(b.region_id).push(b);
    }

    const regions = [];
    const regMap = new Map();
    for (const [rid, items] of byRegion.entries()) {
      const totArea = items.reduce((s, x) => s + x.area_px, 0);
      const dmgItems = items.filter((x) => x.is_intervention_candidate);
      const dmgArea = dmgItems.reduce((s, x) => s + x.area_px, 0);
      const rho = totArea > 0 ? dmgArea / totArea : 0;
      const pCode = rho >= critRho ? "CRITICAL" : rho >= lowRho ? "MEDIUM" : "LOW";
      const summary = {
        region_id: rid,
        total_buildings: items.length,
        candidate_buildings: dmgItems.length,
        damage_density_rho: +rho.toFixed(6),
        damage_density_pct: +(rho * 100).toFixed(2),
        priority_code: pCode,
        max_risk_score: Math.max(...items.map((x) => x.risk_score)),
      };
      regions.push(summary);
      regMap.set(rid, summary);
    }

    const prRank = { CRITICAL: 0, MEDIUM: 1, LOW: 2 };
    regions.sort((a, b) => prRank[a.priority_code] - prRank[b.priority_code] || b.damage_density_rho - a.damage_density_rho);

    for (const b of scored) {
      const s = regMap.get(b.region_id);
      b.region_priority = s.priority_code;
      b.region_damage_density = s.damage_density_rho;
    }

    scored.sort(
      (a, b) =>
        prRank[a.region_priority] - prRank[b.region_priority] ||
        Number(b.is_intervention_candidate) - Number(a.is_intervention_candidate) ||
        b.risk_score - a.risk_score
    );
    scored.forEach((b, idx) => (b.priority_order = idx + 1));

    return { scored, regions };
  }

  function selectActiveCandidates(list, probThresh, medThresh, incMed, incLow, maxStops) {
    const effMed = Math.min(medThresh, Math.max(0, probThresh - 1e-6));
    const enabled = new Set([1]);
    if (incMed) enabled.add(2);
    if (incLow) enabled.add(3);

    let cands = list
      .map((b) => {
        const tier = b.damage_prob >= probThresh ? 1 : b.damage_prob >= effMed ? 2 : 3;
        return { ...b, priority_tier: tier };
      })
      .filter((b) => enabled.has(b.priority_tier));

    cands.sort((a, b) => a.priority_tier - b.priority_tier || b.risk_score - a.risk_score);
    if (maxStops > 0 && cands.length > maxStops) cands = cands.slice(0, maxStops);
    return cands;
  }

  function planTieredRoute(list, depot, probThresh, medThresh, incMed, incLow, retDepot, maxStops) {
    const cands = selectActiveCandidates(list, probThresh, medThresh, incMed, incLow, maxStops);
    const tierCounts = { 1: 0, 2: 0, 3: 0 };
    if (!cands.length) {
      return { stops: [], depot, tierCounts, initial_distance: 0, optimized_distance: 0, return_distance: 0, distance_saved_pct: 0, return_to_depot: retDepot };
    }

    let curPos = depot;
    let initDist = 0;
    let optDist = 0;
    let cumDist = 0;
    let order = 0;
    const stops = [];

    for (const tier of [1, 2, 3]) {
      const tRows = cands.filter((c) => c.priority_tier === tier);
      if (!tRows.length) continue;
      const pts = [curPos].concat(tRows.map((r) => [r.center_x, r.center_y]));
      const rks = [0].concat(tRows.map((r) => r.risk_score));
      const dm = buildDistMatrix(pts);
      const nn = riskWeightedNN(dm, rks);
      initDist += tourDist(nn, dm, false);
      const opt = twoOpt(nn, dm, false);
      optDist += tourDist(opt, dm, false);

      let prev = opt[0];
      for (let k = 1; k < opt.length; k++) {
        const idx = opt[k];
        const row = tRows[idx - 1];
        const sd = dm[prev][idx];
        cumDist += sd;
        order++;
        tierCounts[tier]++;
        stops.push({
          ...row,
          order,
          tier,
          step_distance: +sd.toFixed(1),
          cumulative_distance: +cumDist.toFixed(1),
        });
        prev = idx;
      }
      curPos = [stops[stops.length - 1].center_x, stops[stops.length - 1].center_y];
    }

    let retDist = 0;
    if (retDepot && stops.length) {
      retDist = dist2D(curPos, depot);
      initDist += retDist;
      optDist += retDist;
    }
    const savedPct = initDist > 0 ? ((initDist - optDist) / initDist) * 100 : 0;
    return {
      stops,
      depot,
      tierCounts,
      initial_distance: +initDist.toFixed(1),
      optimized_distance: +optDist.toFixed(1),
      return_distance: +retDist.toFixed(1),
      distance_saved_pct: +savedPct.toFixed(1),
      return_to_depot: retDepot,
    };
  }

  function planGlobalRoute(list, depot, probThresh, medThresh, incMed, incLow, retDepot, maxStops) {
    const cands = selectActiveCandidates(list, probThresh, medThresh, incMed, incLow, maxStops);
    const tierCounts = { 1: 0, 2: 0, 3: 0 };
    if (!cands.length) {
      return { stops: [], depot, tierCounts, initial_distance: 0, optimized_distance: 0, return_distance: 0, distance_saved_pct: 0, return_to_depot: retDepot };
    }

    const pts = [depot].concat(cands.map((r) => [r.center_x, r.center_y]));
    const rks = [0].concat(cands.map((r) => r.risk_score));
    const dm = buildDistMatrix(pts);
    const nn = riskWeightedNN(dm, rks);
    const initDist = tourDist(nn, dm, retDepot);
    let opt = twoOpt(nn, dm, retDepot);
    if (opt.length <= 85) {
      opt = orOpt(opt, dm, retDepot);
      opt = twoOpt(opt, dm, retDepot);
    }
    const optDist = tourDist(opt, dm, retDepot);

    const stops = [];
    let cumDist = 0;
    let prev = opt[0];
    for (let k = 1; k < opt.length; k++) {
      const idx = opt[k];
      const row = cands[idx - 1];
      const sd = dm[prev][idx];
      cumDist += sd;
      tierCounts[row.priority_tier]++;
      stops.push({
        ...row,
        order: k,
        tier: row.priority_tier,
        step_distance: +sd.toFixed(1),
        cumulative_distance: +cumDist.toFixed(1),
      });
      prev = idx;
    }

    const retDist = retDepot && opt.length > 1 ? dm[opt[opt.length - 1]][opt[0]] : 0;
    const savedPct = initDist > 0 ? ((initDist - optDist) / initDist) * 100 : 0;
    return {
      stops,
      depot,
      tierCounts,
      initial_distance: +initDist.toFixed(1),
      optimized_distance: +optDist.toFixed(1),
      return_distance: +retDist.toFixed(1),
      distance_saved_pct: +savedPct.toFixed(1),
      return_to_depot: retDepot,
    };
  }

  /* ------------------ LEAFLET HARİTALARI ------------------ */
  function initLeafletMap(containerId, centerLat, centerLon) {
    if (state.maps[containerId]) {
      state.maps[containerId].remove();
      state.maps[containerId] = null;
    }
    const sat = L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      { attribution: "Esri World Imagery", maxZoom: 19 }
    );
    const dark = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "OpenStreetMap (Koyu)",
      maxZoom: 19,
      className: "dark-tiles",
    });
    const street = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "OpenStreetMap",
      maxZoom: 19,
    });
    const map = L.map(containerId, { center: [centerLat, centerLon], zoom: 16, layers: [sat] });
    L.control.layers({ Uydu: sat, Koyu: dark, Sokak: street }, null, { position: "topright" }).addTo(map);
    state.maps[containerId] = map;
    return map;
  }

  function addDepotMarker(map, lat, lon) {
    const icon = L.divIcon({
      className: "",
      html: '<div class="depot-badge">★</div>',
      iconSize: [30, 30],
      iconAnchor: [15, 15],
    });
    L.marker([lat, lon], { icon, zIndexOffset: 1000 })
      .bindTooltip("<b>Kurtarma Ekibi Başlangıç Üssü (★)</b>", { direction: "top", offset: [0, -12] })
      .bindPopup("<b>Kurtarma Ekibi Başlangıç Üssü (★)</b><br/>Operasyon çıkış merkezi")
      .addTo(map);
  }

  function renderDamageMap(buildings, depot, regionId, probThresh, medThresh) {
    const [cLat, cLon] = getGeoCenter(regionId);
    const map = initLeafletMap("map1", cLat, cLon);
    const [dLat, dLon] = pixelToLatLon(depot[0], depot[1], cLat, cLon);
    const bounds = [[dLat, dLon]];

    for (const b of buildings) {
      const [lat, lon] = pixelToLatLon(b.center_x, b.center_y, cLat, cLon);
      bounds.push([lat, lon]);
      const tier = b.damage_prob >= probThresh ? 1 : b.damage_prob >= medThresh ? 2 : 3;
      const col = tier === 1 ? "#ef4444" : tier === 2 ? "#f59e0b" : "#22c55e";
      const rad = tier === 1 ? 8 : tier === 2 ? 6.8 : 5.6;

      if (tier === 1) {
        L.circle([lat, lon], { radius: 28 + b.risk_score * 20, color: col, weight: 1, opacity: 0.45, fillColor: col, fillOpacity: 0.18 }).addTo(map);
      } else if (tier === 2) {
        L.circle([lat, lon], { radius: 20, color: col, weight: 1, opacity: 0.35, fillColor: col, fillOpacity: 0.12 }).addTo(map);
      }

      const shortId = String(b.building_id).split("_").pop();
      const html = `<div style="min-width:170px;"><b style="color:${col};">${TIER_SHORT[tier]}</b><br/><b>Bina ID:</b> ${shortId}<br/><b>Hasar Olasılığı (P_i):</b> %${(b.damage_prob * 100).toFixed(1)}<br/><b>Risk Skoru (R_i):</b> ${b.risk_score.toFixed(3)}</div>`;
      L.circleMarker([lat, lon], { radius: rad, color: "#ffffff", weight: 1.4, fillColor: col, fillOpacity: 0.94 })
        .bindTooltip(html, { direction: "top", offset: [0, -6] })
        .bindPopup(html)
        .addTo(map);
    }

    addDepotMarker(map, dLat, dLon);
    const leg = L.control({ position: "bottomleft" });
    leg.onAdd = () => {
      const d = L.DomUtil.create("div", "map-legend");
      d.innerHTML = `<div style="font-weight:700;margin-bottom:4px;">Hasar Dağılımı</div>
        <div><span class="dot" style="background:#2563eb;border:1px solid #fff;"></span>Başlangıç Üssü (★)</div>
        <div><span class="dot" style="background:#ef4444;border:1px solid #fff;"></span>Acil Müdahale (P &gt;= %${Math.round(probThresh * 100)})</div>
        <div><span class="dot" style="background:#f59e0b;border:1px solid #fff;"></span>Orta Riskli (%${Math.round(medThresh * 100)}–%${Math.round(probThresh * 100)})</div>
        <div><span class="dot" style="background:#22c55e;border:1px solid #fff;"></span>Hasarsız / Düşük Riskli</div>`;
      return d;
    };
    leg.addTo(map);
    if (bounds.length) map.fitBounds(bounds, { padding: [36, 36], maxZoom: 17 });
  }

  function renderRouteMap(containerId, routeObj, regionId, unifiedColor) {
    const [cLat, cLon] = getGeoCenter(regionId);
    const map = initLeafletMap(containerId, cLat, cLon);
    const [dLat, dLon] = pixelToLatLon(routeObj.depot[0], routeObj.depot[1], cLat, cLon);
    const pts = [{ lat: dLat, lon: dLon, order: 0, tier: 0 }];
    const bounds = [[dLat, dLon]];

    for (const s of routeObj.stops) {
      const [lat, lon] = pixelToLatLon(s.center_x, s.center_y, cLat, cLon);
      bounds.push([lat, lon]);
      pts.push({ ...s, lat, lon });
    }
    if (routeObj.return_to_depot && pts.length > 1) {
      pts.push({ lat: dLat, lon: dLon, order: -1, tier: 99 });
    }

    const tierStyle = {
      1: { color: unifiedColor || "#38bdf8", w: 3.5, op: 0.98, dash: null, sz: 14 },
      2: { color: unifiedColor || "#ff9800", w: 2.8, op: 0.94, dash: null, sz: 13 },
      3: { color: unifiedColor || "#4ade80", w: 2.3, op: 0.88, dash: null, sz: 12 },
      99: { color: "#cbd5e1", w: 2.0, op: 0.78, dash: "6,6", sz: 11 },
    };

    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i];
      const b = pts[i + 1];
      const st = tierStyle[b.tier] || tierStyle[1];
      const seg = [[a.lat, a.lon], [b.lat, b.lon]];
      L.polyline(seg, { color: "#020617", weight: st.w + 2, opacity: st.op * 0.55, dashArray: st.dash }).addTo(map);
      L.polyline(seg, { color: st.color, weight: st.w, opacity: st.op, dashArray: st.dash }).addTo(map);

      const dLa = b.lat - a.lat;
      const dLo = b.lon - a.lon;
      if (Math.hypot(dLa, dLo) > 0.00035) {
        const ang = (Math.atan2(dLo, dLa) * 180) / Math.PI;
        const svg = `<svg width="${st.sz}" height="${st.sz}" viewBox="0 0 16 16" style="transform:rotate(${ang}deg);display:block;filter:drop-shadow(0 0 2px #000);"><polygon points="8,1 14,14 8,10.5 2,14" fill="${st.color}" stroke="#fff" stroke-width="1.4"/></svg>`;
        L.marker([(a.lat + b.lat) / 2, (a.lon + b.lon) / 2], {
          icon: L.divIcon({ className: "", html: svg, iconSize: [st.sz, st.sz], iconAnchor: [st.sz / 2, st.sz / 2] }),
          interactive: false,
          zIndexOffset: 650,
        }).addTo(map);
      }
    }

    addDepotMarker(map, dLat, dLon);
    for (const s of pts.slice(1)) {
      if (s.order <= 0) continue;
      const sz = s.tier === 1 ? 24 : s.tier === 2 ? 21 : 19;
      const col = s.tier === 1 ? "#ef4444" : s.tier === 2 ? "#f59e0b" : "#4ade80";
      const shortId = String(s.building_id).split("_").pop();
      const html = `<div style="min-width:185px;"><b style="color:${col};">Durak #${s.order} · ${shortId}</b><br/><b>Öncelik:</b> Katman ${s.tier} — ${TIER_SHORT[s.tier]}<br/><b>P_i:</b> %${(s.damage_prob * 100).toFixed(1)} | <b>R_i:</b> ${s.risk_score.toFixed(3)}<br/><b>Segment:</b> ${s.step_distance} br</div>`;
      L.marker([s.lat, s.lon], {
        icon: L.divIcon({ className: "", html: `<div class="stop-badge-${s.tier}">${s.order}</div>`, iconSize: [sz, sz], iconAnchor: [sz / 2, sz / 2] }),
        zIndexOffset: s.tier === 1 ? 900 : s.tier === 2 ? 800 : 700,
      })
        .bindTooltip(html, { direction: "top", offset: [0, -10] })
        .bindPopup(html)
        .addTo(map);
    }

    const leg = L.control({ position: "bottomleft" });
    leg.onAdd = () => {
      const d = L.DomUtil.create("div", "map-legend");
      if (unifiedColor) {
        d.innerHTML = `<div style="font-weight:700;margin-bottom:4px;">En Kısa Optimize Rota</div>
          <div><span class="dot" style="background:#2563eb;border:1px solid #fff;"></span>Başlangıç Üssü (★)</div>
          <div><span class="swatch" style="background:${unifiedColor};"></span>Global En Kısa Hat (2-opt / Or-opt)</div>
          <div><span class="dot" style="background:#ef4444;border:1px solid #fff;"></span>Acil · <span class="dot" style="background:#f59e0b;border:1px solid #fff;margin-left:4px;"></span>Orta · <span class="dot" style="background:#22c55e;border:1px solid #fff;margin-left:4px;"></span>Düşük</div>`;
      } else {
        d.innerHTML = `<div style="font-weight:700;margin-bottom:4px;">Katmanlı Rota Akışı</div>
          <div><span class="dot" style="background:#2563eb;border:1px solid #fff;"></span>Başlangıç Üssü (★)</div>
          <div><span class="swatch" style="background:#38bdf8;"></span>Katman 1 — Acil (Kırmızı)</div>
          <div><span class="swatch" style="background:#ff9800;"></span>Katman 2 — Orta (Turuncu)</div>
          <div><span class="swatch" style="background:#4ade80;"></span>Katman 3 — Düşük (Yeşil)</div>`;
      }
      return d;
    };
    leg.addTo(map);
    if (bounds.length) map.fitBounds(bounds, { padding: [36, 36], maxZoom: 17 });
  }

  /* ------------------ SÖZEL GÜZERGAH ------------------ */
  function buildNarrativeText(routeObj, groupByStage) {
    if (!routeObj || !routeObj.stops.length) return "Aktif müdahale durağı bulunamadı.";
    const tc = routeObj.tierCounts;
    const lines = [
      "=== OPTİMİZE EDİLMİŞ ARAMA-KURTARMA ROTA GÜZERGAHI ===",
      `Toplam Durak: ${routeObj.stops.length} | Acil (K1): ${tc[1]} · Orta (K2): ${tc[2]} · Düşük (K3): ${tc[3]}`,
      `Toplam Tahmini Mesafe: ${routeObj.optimized_distance} br (Optimizasyon Kazanımı: %${routeObj.distance_saved_pct})`,
      "",
    ];
    let prev = "Kurtarma Ekibi Başlangıç Üssü (★)";
    let curTier = null;
    for (const s of routeObj.stops) {
      if (groupByStage && s.tier !== curTier) {
        if (curTier !== null) lines.push("");
        lines.push(`--- ${TIER_STAGE[s.tier].title} ---`);
        curTier = s.tier;
      }
      const sid = String(s.building_id).split("_").pop();
      const curr = `Durak #${s.order} (${sid})`;
      lines.push(`Adım ${s.order}: ${prev} -> ${curr} | Öncelik: ${TIER_SHORT[s.tier]} | Risk Skoru (R_i): ${s.risk_score.toFixed(2)} | Segment Mesafesi: ${s.step_distance} br`);
      prev = curr;
    }
    if (routeObj.return_to_depot) {
      lines.push("");
      lines.push(`Dönüş: ${prev} -> Kurtarma Ekibi Başlangıç Üssü (★) | Öncelik: Üsse Dönüş | Segment Mesafesi: ${routeObj.return_distance} br`);
    }
    return lines.join("\n");
  }

  function renderItinerary() {
    const isGlobal = state.itineraryMode === "global";
    const routeObj = isGlobal ? state.lastGlobalRoute : state.lastTieredRoute;
    const box = $("itineraryBox");
    if (!routeObj || !routeObj.stops.length) {
      box.innerHTML = '<div style="color:#94a3b8;padding:10px;">Mevcut eşik değerleriyle rotaya girecek aktif müdahale hedefi bulunamadı.</div>';
      return;
    }

    let html = "";
    let prev = "Kurtarma Ekibi Başlangıç Üssü (<code>★</code>)";
    let activeTier = null;
    for (const s of routeObj.stops) {
      const stg = TIER_STAGE[s.tier];
      if (!isGlobal && s.tier !== activeTier) {
        html += `<div class="stage-header" style="border-left-color:${stg.color};color:${stg.color};">${stg.title}</div>`;
        activeTier = s.tier;
      }
      const sid = String(s.building_id).split("_").pop();
      const curr = `<b>Durak #${s.order} (${sid})</b>`;
      html += `<div class="step-row"><b>Adım ${s.order}:</b> ${prev} &rarr; ${curr} <span class="step-meta">| Öncelik: <b style="color:${stg.color};">${TIER_SHORT[s.tier]}</b> | Risk Skoru (R_i): <b>${s.risk_score.toFixed(2)}</b> | Segment Mesafesi: <b>${s.step_distance} br</b></span></div>`;
      prev = curr;
    }
    if (routeObj.return_to_depot) {
      html += `<div class="stage-header" style="border-left-color:#94a3b8;color:#cbd5e1;"><b>Dönüş:</b> ${prev} &rarr; Kurtarma Ekibi Başlangıç Üssü (<code>★</code>) | Segment Mesafesi: ${routeObj.return_distance} br</div>`;
    }
    box.innerHTML = html;
  }

  /* ------------------ TARAYICI İÇİ CANLI GÖRSEL ANALİZİ ------------------ */
  function rawRubbleScoreFromCanvas(img) {
    const c = document.createElement("canvas");
    c.width = 96;
    c.height = 96;
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0, 96, 96);
    const data = ctx.getImageData(0, 0, 96, 96).data;
    const gray = new Float32Array(96 * 96);
    let desat = 0;
    for (let i = 0, p = 0; i < data.length; i += 4, p++) {
      const r = data[i] / 255, g = data[i + 1] / 255, b = data[i + 2] / 255;
      gray[p] = 0.299 * r + 0.587 * g + 0.114 * b;
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      const sat = mx > 1e-5 ? (mx - mn) / mx : 0;
      if (sat < 0.25) desat++;
    }
    const desatRatio = desat / (96 * 96);

    let edgeCount = 0;
    let sumG = 0, sumG2 = 0, nG = 0;
    const bins = new Int32Array(12);
    let strongN = 0;
    for (let y = 0; y < 95; y++) {
      for (let x = 0; x < 95; x++) {
        const idx = y * 96 + x;
        const gx = gray[idx + 1] - gray[idx];
        const gy = gray[idx + 96] - gray[idx];
        const mag = Math.hypot(gx, gy);
        if (mag > 0.09) edgeCount++;
        sumG += mag;
        sumG2 += mag * mag;
        nG++;
        if (mag > 0.06) {
          const ang = Math.atan2(gy, gx);
          const bi = Math.min(11, Math.max(0, Math.floor(((ang + Math.PI) / (2 * Math.PI)) * 12)));
          bins[bi]++;
          strongN++;
        }
      }
    }
    const edgeDensity = edgeCount / nG;
    const meanG = sumG / nG;
    const gradStd = Math.sqrt(Math.max(0, sumG2 / nG - meanG * meanG));
    let angEnt = 0.35;
    if (strongN >= 20) {
      let h = 0;
      for (let b = 0; b < 12; b++) {
        if (bins[b] > 0) {
          const pr = bins[b] / strongN;
          h -= pr * Math.log2(pr);
        }
      }
      angEnt = h / Math.log2(12);
    }

    let roughSum = 0;
    for (let by = 0; by < 24; by++) {
      for (let bx = 0; bx < 24; bx++) {
        let s = 0, s2 = 0;
        for (let dy = 0; dy < 4; dy++) {
          for (let dx = 0; dx < 4; dx++) {
            const v = gray[(by * 4 + dy) * 96 + (bx * 4 + dx)];
            s += v;
            s2 += v * v;
          }
        }
        const m = s / 16;
        roughSum += Math.sqrt(Math.max(0, s2 / 16 - m * m));
      }
    }
    const localRough = roughSum / (24 * 24);
    return 2.6 * edgeDensity + 3.8 * gradStd + 1.8 * angEnt + 4.5 * localRough + 0.9 * desatRatio;
  }

  function calibrateScores(rawScores) {
    const n = rawScores.length;
    if (!n) return [];
    const absProbs = rawScores.map((r) => 1 / (1 + Math.exp(-Math.max(-8, Math.min(8, r - 3.35)))));
    if (n < 4) return absProbs.map((p) => +Math.min(0.96, Math.max(0.05, p)).toFixed(4));
    const sorted = rawScores.slice().sort((a, b) => a - b);
    const med = sorted[Math.floor(n / 2)];
    const mean = rawScores.reduce((a, b) => a + b, 0) / n;
    const std = Math.sqrt(rawScores.reduce((a, b) => a + (b - mean) ** 2, 0) / n);
    if (std < 1e-5) return absProbs;
    return rawScores.map((r, i) => {
      const z = (r - med) / std;
      const rel = 1 / (1 + Math.exp(-Math.max(-8, Math.min(8, 1.35 * z - 0.15))));
      return +Math.min(0.96, Math.max(0.05, 0.35 * absProbs[i] + 0.65 * rel)).toFixed(4);
    });
  }

  function loadImageFromFile(file) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => resolve({ img, url });
      img.onerror = reject;
      img.src = url;
    });
  }

  function makeThumbUrl(img, sx, sy, sw, sh) {
    const c = document.createElement("canvas");
    c.width = 160;
    c.height = 120;
    c.getContext("2d").drawImage(img, sx, sy, sw, sh, 0, 0, 160, 120);
    return c.toDataURL("image/jpeg", 0.8);
  }

  async function processUploadedFiles() {
    const files = state.uploadedFiles;
    state.uploadedBuildings = [];
    state.uploadedThumbs = {};
    state.uploadMeta = null;
    renderFileList();
    if (!files.length) {
      updateApp();
      return;
    }

    const imgFiles = files.filter((f) => /\.(png|jpe?g|webp)$/i.test(f.name));
    const jsonFiles = files.filter((f) => /\.json$/i.test(f.name));
    const maxSamples = Math.max(8, Math.min(100, Number($("uploadMaxSamples").value) || 48));
    const gridDim = Math.max(3, Math.min(10, Number($("uploadGridDim").value) || 6));

    const patches = [];
    let ingestMode = "";
    let hasJsonCoords = false;

    const jsonByStem = new Map();
    for (const jf of jsonFiles) {
      try {
        const txt = await jf.text();
        jsonByStem.set(jf.name.replace(/\.json$/i, ""), JSON.parse(txt));
      } catch (_) {}
    }

    const matched = imgFiles.filter((f) => jsonByStem.has(f.name.replace(/\.[^.]+$/, "")));
    if (matched.length) {
      hasJsonCoords = true;
      ingestMode = `xBD Uydu Sahnesi + JSON Poligon (${matched.length} sahne)`;
      for (const f of matched.slice(0, 4)) {
        const stem = f.name.replace(/\.[^.]+$/, "");
        const jdata = jsonByStem.get(stem);
        const { img, url } = await loadImageFromFile(f);
        const feats = (jdata.features && jdata.features.xy) || [];
        let added = 0;
        for (let idx = 0; idx < feats.length && added < maxSamples; idx++) {
          const wkt = feats[idx].wkt || "";
          const pairs = [...wkt.matchAll(/(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)/g)].map((m) => [parseFloat(m[1]), parseFloat(m[2])]);
          if (pairs.length < 3) continue;
          const xs = pairs.map((p) => p[0]), ys = pairs.map((p) => p[1]);
          const x1 = Math.max(0, Math.floor(Math.min(...xs))), y1 = Math.max(0, Math.floor(Math.min(...ys)));
          const x2 = Math.min(img.width, Math.ceil(Math.max(...xs))), y2 = Math.min(img.height, Math.ceil(Math.max(...ys)));
          const w = x2 - x1, h = y2 - y1;
          if (w < 30 || h < 30) continue;
          const tmp = document.createElement("canvas");
          tmp.width = w; tmp.height = h;
          tmp.getContext("2d").drawImage(img, x1, y1, w, h, 0, 0, w, h);
          const bid = `${stem}_b${idx + 1}`;
          patches.push({
            building_id: bid,
            disaster_name: (jdata.metadata && jdata.metadata.disaster) || stem,
            scene_id: stem,
            center_x: +(((x1 + x2) / 2) * (1024 / img.width)).toFixed(2),
            center_y: +(((y1 + y2) / 2) * (1024 / img.height)).toFixed(2),
            width_px: w, height_px: h, area_px: w * h,
            raw: rawRubbleScoreFromCanvas(tmp),
            thumb: makeThumbUrl(img, x1, y1, w, h),
          });
          added++;
        }
        URL.revokeObjectURL(url);
      }
    } else if (imgFiles.length === 1) {
      ingestMode = `Tek Uydu/İHA Görüntüsü Otomatik Izgara (${gridDim}x${gridDim})`;
      const f = imgFiles[0];
      const stem = f.name.replace(/\.[^.]+$/, "");
      const { img, url } = await loadImageFromFile(f);
      const tw = Math.floor(img.width / gridDim), th = Math.floor(img.height / gridDim);
      for (let gy = 0; gy < gridDim; gy++) {
        for (let gx = 0; gx < gridDim; gx++) {
          const x1 = gx * tw, y1 = gy * th;
          const x2 = gx === gridDim - 1 ? img.width : (gx + 1) * tw;
          const y2 = gy === gridDim - 1 ? img.height : (gy + 1) * th;
          const tmp = document.createElement("canvas");
          tmp.width = x2 - x1; tmp.height = y2 - y1;
          tmp.getContext("2d").drawImage(img, x1, y1, x2 - x1, y2 - y1, 0, 0, x2 - x1, y2 - y1);
          const bid = `${stem}_z${gy + 1}x${gx + 1}`;
          patches.push({
            building_id: bid,
            disaster_name: stem,
            scene_id: stem,
            center_x: +(((x1 + x2) / 2) * (1024 / img.width)).toFixed(2),
            center_y: +(((y1 + y2) / 2) * (1024 / img.height)).toFixed(2),
            width_px: x2 - x1, height_px: y2 - y1, area_px: (x2 - x1) * (y2 - y1),
            raw: rawRubbleScoreFromCanvas(tmp),
            thumb: makeThumbUrl(img, x1, y1, x2 - x1, y2 - y1),
          });
        }
      }
      URL.revokeObjectURL(url);
    } else {
      const chosen = imgFiles.slice(0, maxSamples);
      ingestMode = `Çoklu Bina Görseli Toplu Analizi (${chosen.length} görsel)`;
      // Organik çakışmasız kentsel dağılım
      const placed = [];
      const minSep = Math.max(38, Math.min(95, 620 / Math.max(1, Math.sqrt(chosen.length) * 1.4)));
      let seed = 42;
      const rand = () => {
        seed = (seed * 1664525 + 1013904223) % 4294967296;
        return seed / 4294967296;
      };
      for (let i = 0; i < chosen.length; i++) {
        let pt = [110 + rand() * 800, 110 + rand() * 800];
        for (let a = 0; a < 45; a++) {
          const cx = 110 + rand() * 800, cy = 110 + rand() * 800;
          if (placed.every(([px, py]) => Math.hypot(cx - px, cy - py) >= minSep)) {
            pt = [cx, cy];
            break;
          }
        }
        placed.push(pt);
        const f = chosen[i];
        const { img, url } = await loadImageFromFile(f);
        const stem = f.name.replace(/\.[^.]+$/, "");
        const bid = `${stem}_${String(i + 1).padStart(3, "0")}`;
        patches.push({
          building_id: bid,
          disaster_name: "canli_yuklenen_afet_bolgesi",
          scene_id: "canli_yuklenen_afet_bolgesi",
          center_x: +pt[0].toFixed(2),
          center_y: +pt[1].toFixed(2),
          width_px: img.width, height_px: img.height, area_px: img.width * img.height,
          raw: rawRubbleScoreFromCanvas(img),
          thumb: makeThumbUrl(img, 0, 0, img.width, img.height),
        });
        URL.revokeObjectURL(url);
      }
    }

    const probs = calibrateScores(patches.map((p) => p.raw));
    state.uploadedBuildings = patches.map((p, i) => ({
      building_id: p.building_id,
      disaster_name: p.disaster_name,
      scene_id: p.scene_id,
      center_x: p.center_x,
      center_y: p.center_y,
      width_px: p.width_px,
      height_px: p.height_px,
      area_px: p.area_px,
      damage_prob: probs[i],
    }));
    patches.forEach((p) => (state.uploadedThumbs[p.building_id] = p.thumb));
    state.uploadMeta = {
      ingestMode,
      count: patches.length,
      coordNote: hasJsonCoords
        ? "xBD JSON WKT Poligon Koordinatları"
        : "Temsili Organik Dağılım (Görsellerde GPS/JSON konum verisi bulunmadığı için seçili bölge merkezine yerleştirildi)",
    };
    state.selectedRegion = null;
    updateApp();
  }

  function renderFileList() {
    const list = $("fileList");
    const btnClear = $("btnClearFiles");
    if (!state.uploadedFiles.length) {
      list.innerHTML = "";
      btnClear.style.display = "none";
      return;
    }
    btnClear.style.display = "block";
    list.innerHTML = state.uploadedFiles
      .map(
        (f, i) =>
          `<div class="file-chip"><span>${f.name.slice(0, 26)}</span><button type="button" data-rm="${i}">×</button></div>`
      )
      .join("");
    list.querySelectorAll("button[data-rm]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.getAttribute("data-rm"));
        state.uploadedFiles.splice(idx, 1);
        processUploadedFiles();
      });
    });
  }

  /* ------------------ ANA GÜNCELLEME DÖNGÜSÜ ------------------ */
  function updateApp() {
    const probThresh = Number($("probThreshold").value);
    const lowRho = Number($("lowRho").value) / 100;
    const critRho = Math.max(lowRho + 0.005, Number($("critRho").value) / 100);
    const medThresh = Math.min(0.45, Math.max(0.10, probThresh - 0.05));
    const startX = 100;
    const startY = 100;
    const incMed = $("chkMedium").checked;
    const incLow = $("chkLow").checked;
    const retDepot = $("chkReturn").checked;
    const maxStops = Number($("maxStops").value) || 0;

    $("lblProb").textContent = probThresh.toFixed(2);
    $("lblLowRho").textContent = `${(lowRho * 100).toFixed(1)}%`;
    $("lblCritRho").textContent = `${(critRho * 100).toFixed(1)}%`;

    const usingUpload = state.sourceMode === "upload" && state.uploadedBuildings.length > 0;
    const activeRaw = usingUpload ? state.uploadedBuildings : window.INITIAL_BUILDINGS;
    $("activeSourceCaption").textContent = usingUpload
      ? `Aktif Veri Kaynağı: Canlı Tarayıcı Analizi — ${state.uploadMeta.ingestMode}  |  Toplam Taranan: ${activeRaw.length}`
      : `Aktif Veri Kaynağı: Hazır Deprem Senaryosu (Palu + Meksika)  |  Toplam Taranan: ${activeRaw.length}`;

    const { scored, regions } = prioritizeBuildings(activeRaw, probThresh, lowRho, critRho);
    if (!regions.length) return;

    const regionSel = $("regionSelect");
    const prevSel = state.selectedRegion;
    regionSel.innerHTML = regions
      .map((r) => `<option value="${r.region_id}">${getGeoCenter(r.region_id)[2]}  •  [${r.priority_code}]</option>`)
      .join("");
    if (prevSel && regions.some((r) => r.region_id === prevSel)) {
      regionSel.value = prevSel;
    } else {
      state.selectedRegion = regions[0].region_id;
      regionSel.value = state.selectedRegion;
    }

    const selReg = regions.find((r) => r.region_id === state.selectedRegion) || regions[0];
    const pm = PRIORITY_META[selReg.priority_code];
    const geoTitle = getGeoCenter(selReg.region_id)[2];
    const banner = $("regionBanner");
    banner.style.background = pm.bg;
    banner.style.borderColor = pm.color;
    banner.innerHTML = `<b>${geoTitle}</b> <span style="opacity:0.45;">|</span> <b style="color:${pm.color};">${pm.label}</b> <span style="opacity:0.45;">•</span> Hasar Yoğunluğu: <b>%${selReg.damage_density_pct}</b> <span style="opacity:0.45;">•</span> Acil Müdahale: <b>${selReg.candidate_buildings} / ${selReg.total_buildings} bina</b>`;

    const regBuildings = scored.filter((b) => b.region_id === selReg.region_id);
    const depot = [startX, startY];
    const tieredRoute = planTieredRoute(regBuildings, depot, probThresh, medThresh, incMed, incLow, retDepot, maxStops);
    const globalRoute = planGlobalRoute(regBuildings, depot, probThresh, medThresh, incMed, incLow, retDepot, maxStops);
    state.lastTieredRoute = tieredRoute;
    state.lastGlobalRoute = globalRoute;

    // 4 Dinamik KPI Kartı
    const nCritRegs = regions.filter((r) => r.priority_code === "CRITICAL").length;
    const bestSaved = Math.max(tieredRoute.distance_saved_pct, globalRoute.distance_saved_pct);
    $("kpiCard1").style.borderTopColor = pm.color;
    $("kpiVal1").textContent = selReg.priority_code;
    $("kpiSub1").textContent = pm.label;
    $("kpiVal2").textContent = `${selReg.candidate_buildings} Bina`;
    $("kpiSub2").textContent = `Seçili bölgedeki ${selReg.total_buildings} bina içinden (P >= %${Math.round(probThresh * 100)})`;
    $("kpiVal3").textContent = `%${selReg.damage_density_pct.toFixed(2)}`;
    $("kpiSub3").textContent = `Veri setinde toplam ${nCritRegs} kritik bölge tespit edildi`;
    $("kpiVal4").textContent = `%${bestSaved.toFixed(1)}`;
    $("kpiSub4").textContent = `En kısa rota: ${globalRoute.optimized_distance} br (${globalRoute.stops.length} hedef)`;

    // Canlı yükleme bilgisi + galeri
    if (usingUpload) {
      $("liveBanner").style.display = "block";
      $("liveBanner").innerHTML = `<b>Canlı Analiz Tamamlandı</b> — Mod: ${state.uploadMeta.ingestMode} | Algı Motoru: Tarayıcı İçi Kalibre Görsel Enkaz Analizörü<br/><span style="color:#94a3b8;">Konum Kaynağı: ${state.uploadMeta.coordNote}</span>`;
      const sortedG = regBuildings.slice().sort((a, b) => b.damage_prob - a.damage_prob).slice(0, 18);
      $("liveGalleryWrap").style.display = "block";
      $("liveGallery").innerHTML = sortedG
        .map((b) => {
          const t = b.damage_prob >= probThresh ? 1 : b.damage_prob >= medThresh ? 2 : 3;
          const col = t === 1 ? "#ef4444" : t === 2 ? "#f59e0b" : "#4ade80";
          const lbl = t === 1 ? "ACİL" : t === 2 ? "ORTA" : "HASARSIZ";
          return `<div class="gal-card"><img src="${state.uploadedThumbs[b.building_id] || ""}" alt=""/><div class="gal-tag" style="color:${col};">${lbl} (%${Math.round(b.damage_prob * 100)})</div><div class="gal-id">${b.building_id.slice(-12)}</div></div>`;
        })
        .join("");
    } else {
      $("liveBanner").style.display = "none";
      $("liveGalleryWrap").style.display = "none";
    }

    // 3 Harita
    const nH = regBuildings.filter((b) => b.damage_prob >= probThresh).length;
    const nM = regBuildings.filter((b) => b.damage_prob >= medThresh && b.damage_prob < probThresh).length;
    const nL = regBuildings.filter((b) => b.damage_prob < medThresh).length;
    $("map1Caption").textContent = `Rota çizgisi olmadan saf hasar dağılımı | Acil Müdahale: ${nH} bina | Orta Riskli: ${nM} bina | Hasarsız / Düşük Riskli: ${nL} bina`;

    renderDamageMap(regBuildings, depot, selReg.region_id, probThresh, medThresh);
    renderRouteMap("map2", tieredRoute, selReg.region_id, null);

    const diffPct = tieredRoute.optimized_distance > 0
      ? ((tieredRoute.optimized_distance - globalRoute.optimized_distance) / tieredRoute.optimized_distance) * 100
      : 0;
    $("cmpTiered").textContent = `${tieredRoute.optimized_distance} br`;
    $("cmpGlobal").textContent = `${globalRoute.optimized_distance} br`;
    $("cmpDiff").textContent = diffPct > 0.05 ? `-%${diffPct.toFixed(1)} daha kısa` : "Eşit mesafe";
    $("cmpSaved").textContent = `%${globalRoute.distance_saved_pct.toFixed(1)}`;
    renderRouteMap("map3", globalRoute, selReg.region_id, "#facc15");

    renderItinerary();

    // Sekme 2: Tablolar
    $("stopsTableBody").innerHTML = globalRoute.stops
      .map(
        (s) =>
          `<tr><td><b>${s.order}</b></td><td>Katman ${s.tier} (${TIER_SHORT[s.tier]})</td><td>${s.building_id}</td><td>${s.center_x}</td><td>${s.center_y}</td><td>${s.damage_prob.toFixed(3)}</td><td><b>${s.risk_score.toFixed(3)}</b></td><td>${s.step_distance}</td><td>${s.cumulative_distance}</td></tr>`
      )
      .join("");

    $("riskTableBody").innerHTML = scored
      .map(
        (b) =>
          `<tr><td>${b.priority_order}</td><td>${b.building_id}</td><td>${b.region_id}</td><td><b>${b.region_priority}</b></td><td>${b.damage_prob.toFixed(3)}</td><td>${b.area_norm.toFixed(3)}</td><td><b>${b.risk_score.toFixed(3)}</b></td><td>${b.is_intervention_candidate ? "Evet" : "Hayır"}</td><td>${b.area_px}</td></tr>`
      )
      .join("");
  }

  function renderStaticReportTabs() {
    const fs = window.FILTERING_STATS || {};
    $("qualityKpis").innerHTML = [
      ["Taranan JSON", fs.total_json_files || 0, "80 Meksika + Palu sahnesi", "#38bdf8"],
      ["İncelenen Poligon", (fs.total_polygons_seen || 0).toLocaleString("tr-TR"), "WKT poligon ayrıştırma", "#f59e0b"],
      ["< 50 px Elenen", (fs.skipped_small_size || 0).toLocaleString("tr-TR"), "Toplamın %91.92'si", "#ef4444"],
      ["Temiz Bina Yaması", (fs.final_buildings_after_review || 0).toLocaleString("tr-TR"), `${fs.final_damaged || 0} Hasarlı + ${fs.final_undamaged || 0} Hasarsız`, "#22c55e"],
    ]
      .map(
        ([l, v, s, c]) =>
          `<div class="kpi-card" style="border-top-color:${c};"><div class="kpi-label">${l}</div><div class="kpi-value">${v}</div><div class="kpi-sub">${s}</div></div>`
      )
      .join("");

    const bars = [
      ["50 px Altı Boyut (Elenen)", fs.skipped_small_size || 0, "#ef4444"],
      ["Kabul Edilen — Hasarsız", fs.final_undamaged || 0, "#22c55e"],
      ["Hariç Tutulan Etiket (Minor/Uncl.)", fs.skipped_excluded_subtype || 0, "#94a3b8"],
      ["Kabul Edilen — Hasarlı", fs.final_damaged || 0, "#f59e0b"],
      ["Aykırı Büyük Alan (>6x Medyan)", fs.skipped_large_area_outlier || 0, "#fb7185"],
      ["En/Boy Oranı Aykırılığı (>4.0)", fs.skipped_aspect_ratio || 0, "#cbd5e1"],
    ];
    const maxB = Math.max(1, ...bars.map((x) => x[1]));
    $("qualityBars").innerHTML = bars
      .map(
        ([lbl, val, col]) =>
          `<div class="bar-row"><div>${lbl}</div><div class="bar-track"><div class="bar-fill" style="width:${Math.max(1.5, (val / maxB) * 100)}%;background:${col};"></div></div><div style="text-align:right;font-weight:700;">${val.toLocaleString("tr-TR")}</div></div>`
      )
      .join("");

    const er = window.EVAL_REPORT || {};
    $("modelKpis").innerHTML = [
      ["Accuracy", `%${((er.accuracy || 0) * 100).toFixed(2)}`, "12 test örneğinden 8 doğru", "#38bdf8"],
      ["Precision (Hasarlı)", `%${((er.precision || 0) * 100).toFixed(2)}`, "Hasarlı tahmin isabeti", "#22c55e"],
      ["Recall (Hasarlı)", `%${((er.recall || 0) * 100).toFixed(2)}`, "6 hasarlıdan 3 yakalandı", "#f59e0b"],
      ["F1-Score (Hasarlı)", `%${((er.f1_score || 0) * 100).toFixed(2)}`, "Macro Avg F1: %65.71", "#ef4444"],
    ]
      .map(
        ([l, v, s, c]) =>
          `<div class="kpi-card" style="border-top-color:${c};"><div class="kpi-label">${l}</div><div class="kpi-value">${v}</div><div class="kpi-sub">${s}</div></div>`
      )
      .join("");

    const cr = er.classification_report || {};
    const rows = [
      ["Hasarsız (undamaged)", cr.undamaged],
      ["Hasarlı (damaged)", cr.damaged],
      ["Macro Avg", cr["macro avg"]],
      ["Weighted Avg", cr["weighted avg"]],
    ];
    $("clsReportBody").innerHTML = rows
      .filter(([, v]) => v)
      .map(
        ([name, v]) =>
          `<tr><td><b>${name}</b></td><td>${v.precision.toFixed(4)}</td><td>${v.recall.toFixed(4)}</td><td>${v["f1-score"].toFixed(4)}</td><td>${v.support}</td></tr>`
      )
      .join("");
  }

  /* ------------------ OLAY DİNLEYİCİLERİ ------------------ */
  function bindEvents() {
    $("sourceMode").addEventListener("change", (e) => {
      state.sourceMode = e.target.value;
      $("uploadSection").style.display = state.sourceMode === "upload" ? "block" : "none";
      state.selectedRegion = null;
      updateApp();
    });

    $("fileInput").addEventListener("change", (e) => {
      const added = Array.from(e.target.files || []);
      state.uploadedFiles = state.uploadedFiles.concat(added);
      e.target.value = "";
      processUploadedFiles();
    });

    $("btnClearFiles").addEventListener("click", () => {
      state.uploadedFiles = [];
      processUploadedFiles();
    });

    $("geoMode").addEventListener("change", (e) => {
      const v = e.target.value;
      $("geoSearchBox").style.display = v === "search" ? "block" : "none";
      $("geoManualBox").style.display = v === "manual" ? "block" : "none";
      if (v === "manual") {
        state.customGeo = [Number($("manualLat").value), Number($("manualLon").value), "Özel Afet Bölgesi"];
      } else if (v !== "search") {
        state.customGeo = null;
      }
      updateApp();
    });

    $("btnSearchPlace").addEventListener("click", async () => {
      const q = $("placeQuery").value.trim();
      if (!q) return;
      $("geoSearchStatus").textContent = "Konum aranıyor...";
      try {
        const res = await fetch(`https://nominatim.openstreetmap.org/search?format=json&limit=1&q=${encodeURIComponent(q)}`);
        const data = await res.json();
        if (data && data.length) {
          const top = data[0];
          const parts = String(top.display_name || q).split(",").map((s) => s.trim());
          const label = parts.slice(0, 2).join(", ");
          state.customGeo = [parseFloat(top.lat), parseFloat(top.lon), label];
          $("geoSearchStatus").textContent = `Bulunan: ${label} (${state.customGeo[0].toFixed(4)}, ${state.customGeo[1].toFixed(4)})`;
          updateApp();
        } else {
          $("geoSearchStatus").textContent = "Konum bulunamadı.";
        }
      } catch (_) {
        $("geoSearchStatus").textContent = "Konum servisine erişilemedi.";
      }
    });

    ["manualLat", "manualLon"].forEach((id) => {
      $(id).addEventListener("change", () => {
        if ($("geoMode").value === "manual") {
          state.customGeo = [Number($("manualLat").value), Number($("manualLon").value), "Özel Afet Bölgesi"];
          updateApp();
        }
      });
    });

    ["probThreshold", "lowRho", "critRho", "chkMedium", "chkLow", "chkReturn", "maxStops"].forEach((id) => {
      $(id).addEventListener("input", updateApp);
      $(id).addEventListener("change", updateApp);
    });

    ["uploadGridDim", "uploadMaxSamples"].forEach((id) => {
      $(id).addEventListener("change", () => {
        if (state.uploadedFiles.length) processUploadedFiles();
      });
    });

    $("regionSelect").addEventListener("change", (e) => {
      state.selectedRegion = e.target.value;
      updateApp();
    });

    document.querySelectorAll(".tab-btn[data-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn[data-tab]").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        $(btn.getAttribute("data-tab")).classList.add("active");
        // Leaflet haritalarının yeniden boyutlanmasını tetikle
        if (btn.getAttribute("data-tab") === "tabMaps") {
          setTimeout(() => Object.values(state.maps).forEach((m) => m && m.invalidateSize()), 80);
        }
      });
    });

    document.querySelectorAll(".tab-btn[data-it]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn[data-it]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.itineraryMode = btn.getAttribute("data-it");
        renderItinerary();
      });
    });

    $("btnDownloadTxt").addEventListener("click", () => {
      const isGlobal = state.itineraryMode === "global";
      const txt = buildNarrativeText(isGlobal ? state.lastGlobalRoute : state.lastTieredRoute, !isGlobal);
      const blob = new Blob([txt], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${isGlobal ? "en_kisa_optimize_guzergah" : "katmanli_kurtarma_guzergahi"}_${state.selectedRegion || "bolge"}.txt`;
      a.click();
      URL.revokeObjectURL(url);
    });

    $("btnCopyTxt").addEventListener("click", async () => {
      const isGlobal = state.itineraryMode === "global";
      const txt = buildNarrativeText(isGlobal ? state.lastGlobalRoute : state.lastTieredRoute, !isGlobal);
      try {
        await navigator.clipboard.writeText(txt);
        $("copyStatus").textContent = "Kopyalandı.";
        setTimeout(() => ($("copyStatus").textContent = ""), 2200);
      } catch (_) {
        $("copyStatus").textContent = "Kopyalama izni reddedildi.";
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    renderStaticReportTabs();
    bindEvents();
    updateApp();
  });
})();
