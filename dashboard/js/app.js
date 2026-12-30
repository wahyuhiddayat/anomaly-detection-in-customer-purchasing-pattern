const SHOWN_ROUTES = 8;
const SHOWN_ROWS = 12;
const PHONE = matchMedia("(max-width: 820px)");
const LIMITS = { support: 0.03, confidence: 0.3, lift: 1.5 };
const TEXT = {
  id: {
    title: "Produk yang sering dibeli bersama",
    lede: "Berdasarkan transaksi toko online di Inggris pada Desember 2010 hingga Desember 2011.",
    segmentGroup: "Segmen pelanggan",
    orders: (frequency) => `Rata-rata ${n(frequency, 1)} transaksi`,
    kinds: ["jarang berbelanja, tetapi masih aktif", "sudah lama tidak berbelanja", "sering berbelanja", "sangat sering berbelanja dengan nilai belanja yang tinggi"],
    who: ({ customers, spending, recency }, kind) => `Segmen ini terdiri dari ${n(customers)} pelanggan yang ${kind}. Rata-rata total belanja setiap pelanggan sebesar £${n(spending)}, dengan pembelian terakhir ${n(recency)} hari sebelum periode data berakhir.`,
    unusual: (count) => `${count} pasangan anomali`,
    meaning: "Pasangan berikut menonjol dibandingkan pasangan lain dalam segmen yang sama.",
    groups: [["Sering dibeli bersama", "% invoice"], ["Berkaitan erat", "Peluang"]],
    reasons: {
      often: (typical) => `Pasangan ini ditandai karena persentasenya lebih tinggi daripada median segmen ini (${typical}%).`,
      close: (chance, typical) => `Pasangan ini ditandai karena kedua produknya berkaitan erat. Hingga ${chance}% invoice yang berisi salah satu produk juga berisi produk lainnya, sedangkan median segmen ini ${typical}%.`,
      neighbours: "Pasangan ini hanya ditandai oleh Local Outlier Factor karena berbeda dari pasangan lain yang paling mirip dengannya.",
    },
    pairColumn: "Pasangan produk", partnerColumn: "Produk", shareColumn: "% invoice",
    share: "Persentase invoice yang berisi kedua produk",
    back: (name) => `Kembali ke ${name}`,
    partners: (count) => `Produk ini sering dibeli bersama ${count} produk lain.`,
    topRoutes: `Denah hanya menampilkan ${SHOWN_ROUTES} pasangan yang paling sering dibeli.`,
    noPartners: (name) => `Pada segmen ${name}, tidak ada pasangan dengan produk ini yang memenuhi batas minimum.`,
    elsewhere: "Pasangan pada segmen lain",
    pairCount: (count) => `${count} pasangan`,
    more: (count) => `Tampilkan ${count} pasangan lainnya`,
    status: ["Tidak memenuhi batas minimum", "Normal", "Ditandai oleh satu metode", "Anomali"],
    fact: (share, count, total, lift) => `Kedua produk dibeli bersama pada ${count} dari ${total} invoice (${share}%). Frekuensi ini ${lift} kali lebih tinggi daripada jika keduanya dibeli bersama secara kebetulan.`,
    under: {
      support: (share, count, total) => `Kedua produk hanya dibeli bersama pada ${count} dari ${total} invoice (${share}%), sedangkan batas minimumnya 3%.`,
      confidence: (share) => `Hanya ${share}% invoice yang berisi salah satu produk juga berisi produk lainnya, sedangkan batas minimumnya 30%.`,
      lift: (lift) => `Nilai lift pasangan ini hanya ${lift}, sedangkan batas minimumnya 1,5.`,
    },
    advice: {
      review: "Pasangan ini perlu ditinjau sebelum digunakan untuk promosi.",
      test: "Pasangan ini layak diuji sebagai paket bundling.",
      weak: "Pola pasangan ini belum cukup stabil untuk dijadikan paket bundling.",
    },
    sameSegments: "Persentase invoice pada setiap segmen",
    hint: "Klik produk untuk melihat pasangannya",
    touchHint: "Ketuk denah untuk memperbesar, lalu pilih produk",
    skip: "Lewati ke daftar produk",
    origins: { table: "tabel", directory: "daftar produk" },
    legend: { unusual: "Pasangan anomali", ordinary: "Pasangan lainnya", person: "Mewakili 1% invoice" },
    canvas: (names) => `Denah toko berisi 100 produk. Jalur yang ditampilkan: ${names}.`,
    zoom: { in: "Perbesar denah", out: "Perkecil denah", reset: "Tampilkan seluruh denah" },
    compareTitle: "Perbandingan segmen",
    compare: ({ flagged, total, once, twice }) => `Sebanyak ${flagged} dari ${total} pasangan produk tergolong anomali. Dari jumlah tersebut, ${once} pasangan merupakan anomali di satu segmen dan ${twice} pasangan di dua segmen. Setiap pasangan dinilai terhadap pasangan lain dalam segmennya sehingga hasilnya dapat berbeda antarsegmen.`,
    muted: "Tidak memenuhi batas minimum",
    directoryTitle: "Daftar produk",
    methodTitle: "Metode",
    steps: ["Pelanggan dikelompokkan menggunakan K-Means berdasarkan waktu pembelian terakhir, frekuensi pembelian, dan total belanja. Tahap ini mencakup 4.319 pelanggan.", "Pasangan produk pada setiap segmen dicari menggunakan FP-Growth dengan batas minimum support 3%, confidence 30%, dan lift 1,5.", "Pasangan yang menyimpang dideteksi menggunakan Isolation Forest dan Local Outlier Factor. Pasangan tergolong anomali jika ditandai oleh kedua metode."],
    links: (notebook, paper) => `Analisis lengkap dapat dibaca pada ${notebook} dan ${paper}.`,
    notebook: "notebook", paper: "paper",
    limitsTitle: "Keterbatasan",
    limits: ["Akurasi deteksi tidak dapat diukur karena dataset tidak memiliki label anomali.", "Hasil deteksi tidak dapat digunakan sebagai bukti penipuan.", "Segmen Loyal hanya terdiri dari 19 pelanggan. Segmen VIP tidak ditampilkan karena hanya terdiri dari 3 pelanggan.", "Pengaruh bundling terhadap penjualan belum diuji.", "Susunan rak merupakan ilustrasi karena toko ini berjualan secara online."],
  },
  en: {
    title: "Products often bought together",
    lede: "Transactions from a UK online shop, December 2010 to December 2011.",
    segmentGroup: "Customer segment",
    orders: (frequency) => `${n(frequency, 1)} orders each`,
    kinds: ["order rarely but are still active", "have not ordered for a long time", "order often", "order very often and spend a lot"],
    who: ({ customers, spending, recency }, kind) => `The ${n(customers)} customers in this segment ${kind}. On average, they spent £${n(spending)} in total and last ordered ${n(recency)} days before the data ends.`,
    unusual: (count) => `${count} anomalous pairs`,
    meaning: "Compared with the other pairs in this segment.",
    groups: [["Bought together more often", "% of invoices"], ["More closely linked", "Chance"]],
    reasons: {
      often: (typical) => `Flagged because it is bought together more often. The median in this segment is only ${typical}% of invoices.`,
      close: (chance, typical) => `Flagged because the link is closer. When one product is bought, the chance of buying the other is up to ${chance}%. The median in this segment is ${typical}%.`,
      neighbours: "Flagged only by Local Outlier Factor, which compares it with the most similar pairs.",
    },
    pairColumn: "Pair", partnerColumn: "Bought with", shareColumn: "% of invoices",
    share: "Share of invoices with both products",
    back: (name) => `Back to ${name}`,
    partners: (count) => `This product has ${count} ${count === "1" ? "pair" : "pairs"}.`,
    topRoutes: `The plan shows the top ${SHOWN_ROUTES}.`,
    noPartners: (name) => `No pairs meet the minimum in the ${name} segment.`,
    elsewhere: "Other segments",
    pairCount: (count) => `${count} ${count === 1 ? "pair" : "pairs"}`,
    more: (count) => `Show ${count} more`,
    status: ["Below the minimum", "Ordinary", "Flagged by one method", "Anomalous"],
    fact: (share, count, total, lift) => `Both products appear in ${count} of ${total} invoices (${share}%). That is ${lift} times what we would expect if they were unrelated.`,
    under: {
      support: (share, count, total) => `Both products appear in only ${count} of ${total} invoices (${share}%). The minimum is 3%.`,
      confidence: (share) => `At most ${share}% of invoices with one product also include the other. The minimum is 30%.`,
      lift: (lift) => `They appear together ${lift} times as often as expected. The minimum is 1.5 times.`,
    },
    advice: {
      review: "Review it before using it in a promotion.",
      test: "Worth testing as a bundle.",
      weak: "The pattern is not stable enough for a bundle.",
    },
    sameSegments: "In each segment",
    hint: "Choose a product to see its pairs",
    touchHint: "Tap the plan to move closer, then choose a product",
    skip: "Skip to the product list",
    origins: { table: "the table", directory: "the product list" },
    legend: { unusual: "Anomalous pair", ordinary: "Other pair", person: "1% of invoices" },
    canvas: (names) => `Shop plan with 100 products. Routes shown: ${names}.`,
    zoom: { in: "Zoom in", out: "Zoom out", reset: "Show the whole shop" },
    compareTitle: "Across segments",
    compare: ({ flagged, total, once, twice }) => `${flagged} of ${total} pairs were flagged as anomalous. Of those, ${once} were flagged in one segment and ${twice} in two. Each pair is compared with the other pairs in the same segment.`,
    muted: "Below the minimum",
    directoryTitle: "Products",
    methodTitle: "Method",
    steps: ["K-Means grouped 4,319 customers by last purchase, frequency, and total spending.", "FP-Growth found product pairs in each segment, with minimums of 3% support, 30% confidence, and 1.5 lift.", "Isolation Forest and Local Outlier Factor flagged pairs that differ from the rest. A pair is anomalous when both flagged it."],
    links: (notebook, paper) => `The full analysis is in the ${notebook} and the ${paper}.`,
    notebook: "notebook", paper: "paper",
    limitsTitle: "Limitations",
    limits: ["Detection accuracy cannot be measured because the data have no anomaly labels.", "An anomalous pair is not a sign of fraud.", "The Loyal segment has only 19 customers. The VIP segment is not shown because it has only 3.", "The effect of bundling on sales has not been tested.", "The shelf layout is only an illustration."],
  },
};
const SEGMENTS = DATA.segments.map((segment, index) => ({ ...segment, name: ["Casual", "Inactive", "Frequent", "Loyal"][index] }));
const PAIRS = DATA.pairs.map(([first, second, ...values]) => ({
  first, second, values: values.map(([support, confidence, lift, status, stable, reason]) => ({ support, confidence, lift, status, stable, reason })),
}));
const PRODUCT = Object.fromEntries(PRODUCTS.map((product) => [product.id, product]));
const ARROW = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M16 10H4M9 5l-5 5 5 5"/></svg>';
const PERSON = '<svg viewBox="0 0 12 22" aria-hidden="true"><circle cx="6" cy="4" r="3.2" fill="#C98D63"/><path d="M2.8 3.6a3.2 3.2 0 0 1 6.4 0z" fill="#161817"/><path d="M2 9.5a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2V15H2z" fill="#5B615E"/><path d="M3 15h2.4v6H3zM6.6 15H9v6H6.6z" fill="#161817"/></svg>';
const state = { language: "id", segment: 0, product: null, pair: null, expanded: false, origin: null };
const byId = (id) => document.getElementById(id);

/** Return the texts in the current language. */
function t() {
  return TEXT[state.language];
}

/** Format a number for the current language. */
function n(value, decimals = 0) {
  return value.toLocaleString(state.language === "id" ? "id-ID" : "en-GB", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
}

/** Format a share as a percentage, keeping values under a limit visibly under it. */
function percent(share, limit = 0, decimals = 1) {
  const value = share * 100;
  return n(value, value < limit && Number(value.toFixed(decimals)) >= limit ? decimals + 1 : decimals);
}

/** Return the name of a product in the current language. */
function nameOf(id) {
  return PRODUCT[id].name[state.language === "id" ? 0 : 1];
}

/** Name both products of a pair, starting with the given one. */
function pairName({ first, second }, start = first) {
  const other = start === first ? second : first;
  return `${nameOf(start)} + ${nameOf(other).replace(/^[A-Z](?![A-Z-])/, (letter) => letter.toLowerCase())}`;
}

/** Return the pairs that pass the thresholds in a segment, most frequent first. */
function pairsIn(segment, keep = () => true) {
  return PAIRS.filter((pair) => pair.values[segment].status && keep(pair)).sort((a, b) => b.values[segment].support - a.values[segment].support);
}

/** Return the pairs that contain a product in a segment. */
function partnersOf(product, segment) {
  return pairsIn(segment, ({ first, second }) => first === product || second === product);
}

/** Return the pairs that both methods flagged in a segment. */
function unusualIn(segment) {
  return pairsIn(segment, ({ values }) => values[segment].status === 3);
}

/** Draw the pictograms of the given products in the colour of their shelves. */
function icons(...products) {
  return `<span class="icons">${products.map((id) => `<svg viewBox="0 0 48 48" style="color:${DEPARTMENTS.find((department) => department.id === PRODUCT[id].department).color}" aria-hidden="true">${PRODUCT[id].art}</svg>`).join("")}</span>`;
}

/** Build a list of pairs as buttons, with the invoice share or the chance on the right. */
function pairList(pairs, { start = null, heads = [t().partnerColumn, t().shareColumn], measure = "support" } = {}) {
  return `<p class="heads"><span>${heads[0]}</span><span>${heads[1]}</span></p><ul class="pairs">${pairs.map((pair) => {
    const { status, [measure]: value } = pair.values[state.segment];
    const other = pair.first === start ? pair.second : pair.first, label = start ? nameOf(other) : pairName(pair);
    return `<li><button type="button" data-pair="${PAIRS.indexOf(pair)}">${start ? icons(other) : icons(pair.first, pair.second)}<span><span class="${start && status === 3 ? "flagged" : ""}">${label}</span></span><b>${percent(value, 0, measure === "support" ? 1 : 0)}%</b></button></li>`;
  }).join("")}</ul>`;
}

/** Say why the models flagged a pair in the current segment. */
function whyFlagged({ status, confidence, reason }) {
  const { typicalSupport, typicalConfidence } = SEGMENTS[state.segment];
  if (status < 2) return "";
  if (!reason) return t().reasons.neighbours;
  return reason === 1 ? t().reasons.often(percent(typicalSupport)) : t().reasons.close(percent(confidence, 0, 0), percent(typicalConfidence, 0, 0));
}

/** Explain a pair in the current segment. */
function explain({ values }) {
  const { support, confidence, lift, status, stable } = values[state.segment], total = SEGMENTS[state.segment].invoices;
  const count = n(Math.round(support * total));
  const reason = support < LIMITS.support ? t().under.support(percent(support, 3), count, n(total))
    : confidence < LIMITS.confidence ? t().under.confidence(percent(confidence, 30, 0))
    : t().under.lift(n(lift, lift < 1.5 && lift >= 1.45 ? 2 : 1));
  const advice = !status ? "" : status > 1 ? "review" : stable ? "test" : "weak";
  return `<p class="verdict s${status}">${t().status[status]}</p><p class="fact">${status ? t().fact(percent(support), count, n(total), n(lift, 1)) : reason}</p>${status > 1 ? `<p class="fact">${whyFlagged(values[state.segment])}</p>` : ""}${advice ? `<p class="fact advice">${t().advice[advice]}</p>` : ""}`;
}

/** Show the selected segment. */
function segmentView() {
  const unusual = unusualIn(state.segment);
  const groups = t().groups.map((heads, index) => {
    const measure = index ? "confidence" : "support";
    const pairs = unusual.filter(({ values }) => values[state.segment].reason === index + 1).sort((a, b) => b.values[state.segment][measure] - a.values[state.segment][measure]);
    return pairs.length ? pairList(pairs, { heads, measure }) : "";
  }).join("");
  return `<p class="who">${t().who(SEGMENTS[state.segment], t().kinds[state.segment])}</p><h2>${t().unusual(unusual.length)}</h2><p class="note">${t().meaning}</p>${groups}`;
}

/** Show all partners of the selected product. */
function productView() {
  const { name } = SEGMENTS[state.segment], partners = partnersOf(state.product, state.segment);
  const rows = state.expanded ? partners : partners.slice(0, SHOWN_ROWS), hidden = partners.length - rows.length;
  const body = partners.length
    ? `<p class="note">${t().partners(n(partners.length))} ${partners.length > SHOWN_ROUTES ? t().topRoutes : ""}</p>${pairList(rows, { start: state.product })}${hidden ? `<button type="button" class="more" data-more>${t().more(hidden)}</button>` : ""}`
    : `<p class="fact">${t().noPartners(name)}</p><h3>${t().elsewhere}</h3><ul class="pairs">${SEGMENTS.map((other, index) => index === state.segment ? "" : `<li><button type="button" data-segment="${index}"><span>${other.name}</span><b>${t().pairCount(partnersOf(state.product, index).length)}</b></button></li>`).join("")}</ul>`;
  return `<button type="button" class="back" data-back>${ARROW}${t().back(state.origin ? t().origins[state.origin.place] : name)}</button>${icons(state.product)}<h2>${nameOf(state.product)}</h2>${body}`;
}

/** Show the selected pair and its status in every segment. */
function pairView() {
  const pair = PAIRS[state.pair], widest = Math.max(...pair.values.map(({ support }) => support));
  const bars = pair.values.map(({ support, status }, index) => `<li><button type="button" class="s${status}" data-segment="${index}" aria-pressed="${index === state.segment}" aria-label="${SEGMENTS[index].name}: ${percent(support, 3)}%. ${t().status[status]}"><span>${SEGMENTS[index].name}</span><i style="width:${support / widest * 100}%"></i><span>${percent(support, 3)}%</span></button></li>`).join("");
  const back = state.product ? t().back(nameOf(state.product)) : t().back(state.origin ? t().origins[state.origin.place] : SEGMENTS[state.segment].name);
  return `<button type="button" class="back" data-back>${ARROW}${back}</button>${icons(pair.first, pair.second)}<h2>${pairName(pair, state.product ?? pair.first)}</h2>${explain(pair)}<h3>${t().sameSegments}</h3><ul class="bars">${bars}</ul>`;
}

/** Fill the comparison table with every pair that is unusual somewhere. */
function drawTable() {
  const rows = SEGMENTS.flatMap((_, segment) => unusualIn(segment).filter(({ values }) => values.findIndex(({ status }) => status === 3) === segment));
  const twice = rows.filter(({ values }) => values.filter(({ status }) => status === 3).length === 2).length;
  byId("compareText").textContent = t().compare({ flagged: rows.length, total: PAIRS.length, twice, once: rows.length - twice });
  byId("tableKey").innerHTML = `<li>${t().share}</li><li><i class="swatch"></i>${t().legend.unusual}</li><li><i class="muted">${n(0, 1)}%</i>${t().muted}</li>`;
  byId("table").innerHTML = `<thead><tr><th scope="col">${t().pairColumn}</th>${SEGMENTS.map(({ name }) => `<th scope="col">${name}</th>`).join("")}</tr></thead><tbody>${rows.map((pair) => {
    const index = PAIRS.indexOf(pair), home = pair.values.findIndex(({ status }) => status === 3);
    return `<tr><th scope="row"><button type="button" data-pair="${index}" data-segment="${home}">${pairName(pair)}</button></th>${pair.values.map(({ support, status }, segment) => `<td><button type="button" class="s${status}" data-pair="${index}" data-segment="${segment}" aria-label="${pairName(pair)}, ${SEGMENTS[segment].name}: ${percent(support, 3)}%. ${t().status[status]}">${percent(support, 3)}%</button></td>`).join("")}</tr>`;
  }).join("")}</tbody>`;
}

// Small departments follow each other so that two of them fill one row.
const SHELF_ORDER = ["table", "baking", "decor", "storage", "gifts", "care", "light", "toys", "bags", "festive", "home"];

/** Fill the directory with all products, standing on one shelf per department. */
function drawDirectory() {
  byId("departments").innerHTML = SHELF_ORDER.map((id) => {
    const { name, color } = DEPARTMENTS.find((department) => department.id === id);
    const products = PRODUCTS.filter(({ department }) => department === id);
    return `<section style="--shelf:${color};--items:${products.length}"><h3>${name[state.language === "id" ? 0 : 1]}</h3><div>${products.map((product) => `<button type="button" data-product="${product.id}"><svg viewBox="0 0 48 48" style="color:${product.color}" aria-hidden="true">${product.art}</svg><span>${nameOf(product.id)}</span></button>`).join("")}</div></section>`;
  }).join("");
}

/** Write everything that depends only on the language. */
function drawTexts() {
  document.documentElement.lang = state.language;
  document.title = t().title;
  document.querySelectorAll("[data-text]").forEach((element) => { element.textContent = t()[element.dataset.text]; });
  document.querySelectorAll("[data-language]").forEach((button) => button.setAttribute("aria-pressed", button.dataset.language === state.language));
  document.querySelectorAll("[data-zoom]").forEach((button) => button.setAttribute("aria-label", t().zoom[button.dataset.zoom]));
  byId("segments").setAttribute("aria-label", t().segmentGroup);
  byId("segments").innerHTML = SEGMENTS.map(({ name, frequency }, index) => `<button type="button" data-segment="${index}"><b>${name}</b><span>${t().orders(frequency)}</span></button>`).join("");
  byId("skip").textContent = t().skip;
  drawHint();
  byId("key").innerHTML = `<li><i class="route"></i>${t().legend.unusual}</li><li class="other"><i class="route plain"></i>${t().legend.ordinary}</li><li>${PERSON}${t().legend.person}</li>`;
  byId("steps").innerHTML = t().steps.map((step) => `<li>${step}</li>`).join("");
  byId("limits").innerHTML = t().limits.map((limit) => `<li>${limit}</li>`).join("");
  byId("links").innerHTML = t().links(`<a href="../notebook/anomaly_detection.html">${t().notebook}</a>`, `<a href="../paper/main.pdf">${t().paper}</a>`);
  drawTable();
  drawDirectory();
}

/** Say how to use the plan on the current screen. */
function drawHint() {
  byId("hint").textContent = PHONE.matches ? t().touchHint : t().hint;
}

/** Write the selection as an address, such as #casual/candle or #casual/bag/hook. */
function addressOf({ segment, product, pair }) {
  const parts = [SEGMENTS[segment].name.toLowerCase(), ...(pair !== null ? [PAIRS[pair].first, PAIRS[pair].second] : product ? [product] : [])];
  return `#${parts.map(encodeURIComponent).join("/")}`;
}

/** Read a selection from an address and ignore names that do not exist. */
function readAddress(hash) {
  let parts = [];
  try { parts = hash.slice(1).split("/").map(decodeURIComponent); } catch { /* A damaged address opens the start view. */ }
  const [segmentName, first, second] = parts, segment = SEGMENTS.findIndex(({ name }) => name.toLowerCase() === segmentName);
  const pair = PAIRS.findIndex((item) => item.first === first && item.second === second);
  return { segment: Math.max(0, segment), product: !second && PRODUCT[first] ? first : null, pair: pair < 0 ? null : pair, expanded: false, origin: null };
}

/** Return the part of the state that belongs to the browser history. */
function selection() {
  const { segment, product, pair, origin } = state;
  return { segment, product, pair, origin };
}

/** Store the selection as a new step in the browser history. */
function remember() {
  if (addressOf(state) !== location.hash) history.pushState(selection(), "", addressOf(state));
  else history.replaceState(selection(), "");
}

/** Close the open pair or product and return to the place where it was chosen. */
function goBack() {
  const { origin } = state;
  if (state.pair !== null && state.product) state.pair = null;
  else Object.assign(state, { pair: null, product: null, origin: null });
  update({ focus: true });
  remember();
  if (origin && !state.product) {
    const button = document.querySelector(origin.selector);
    button.scrollIntoView({ block: "center" });
    button.focus({ preventScroll: true });
  }
}

/** Return the pairs that the plan should show as routes. */
function visiblePairs() {
  const pairs = state.pair !== null ? [PAIRS[state.pair]] : state.product ? partnersOf(state.product, state.segment).slice(0, SHOWN_ROUTES) : unusualIn(state.segment);
  return pairs.map((pair) => ({ first: pair.first, second: pair.second, ...pair.values[state.segment] }));
}

/** Update the panel and the plan after a selection. */
function update({ focus = false } = {}) {
  document.querySelectorAll("#segments button").forEach((button, index) => button.setAttribute("aria-pressed", index === state.segment));
  byId("detail").innerHTML = state.pair !== null ? pairView() : state.product ? productView() : segmentView();
  byId("detail").scrollTop = 0;
  byId("shop").classList.toggle("close", state.pair !== null || state.product !== null);
  const pairs = visiblePairs(), names = pairs.map((pair) => pairName(pair)).join("; ");
  byId("canvas").setAttribute("aria-label", t().canvas(names || "-"));
  byId("spoken").textContent = `${SEGMENTS[state.segment].name}. ${byId("detail").querySelector("h2").textContent}.`;
  shop.show(pairs, { close: state.pair !== null || state.product !== null, lone: state.product });
  // Replaced buttons lose focus, so keyboard users continue from the panel.
  if (focus) byId("detail").focus({ preventScroll: true });
}

/** Scroll to the plan. On phones, the details follow directly below it. */
function showPlan(fromBelow = false) {
  if (PHONE.matches) byId("plan").scrollIntoView();
  else if (fromBelow) byId("shop").scrollIntoView();
}

/** Apply a click on any segment, pair, product, or navigation button. */
function choose({ target }) {
  const button = target.closest("button");
  if (!button) return;
  const { language, segment, pair, product, zoom } = button.dataset, inPanel = byId("detail").contains(button);
  if (language) {
    state.language = language;
    try { localStorage.setItem("language", language); } catch { /* Private windows may block storage. */ }
    drawTexts();
    update();
  } else if (zoom) {
    if (zoom === "reset") shop.fly(shop.overview()); else shop.zoom(zoom === "in" ? 1.5 : 1 / 1.5);
  } else if ("more" in button.dataset) {
    state.expanded = true;
    update({ focus: true });
  } else if ("back" in button.dataset) {
    goBack();
  } else if (segment ?? pair ?? product) {
    const inTable = button.closest("table"), inDirectory = button.closest(".departments"), again = Number(segment) === state.segment;
    if (segment) state.segment = Number(segment);
    if (pair) state.pair = Number(pair);
    if (product) Object.assign(state, { product, pair: null });
    if (pair && !inPanel) state.product = null;
    // The segment buttons keep the open pair for comparison. Pressing the current segment returns to its overview.
    if (segment && !pair && !inPanel && again) Object.assign(state, { pair: null, product: null, origin: null });
    if (inTable) state.origin = { place: "table", selector: `#table [data-pair="${pair}"][data-segment="${segment}"]` };
    if (inDirectory) state.origin = { place: "directory", selector: `#departments [data-product="${product}"]` };
    state.expanded = false;
    update({ focus: inPanel || Boolean(inTable || inDirectory) });
    remember();
    if (inTable || inDirectory || inPanel) showPlan(Boolean(inTable || inDirectory));
  }
}

try { state.language = localStorage.getItem("language") ?? state.language; } catch { /* Private windows may block storage. */ }
if (!TEXT[state.language]) state.language = "id";
const shop = new Shop(byId("canvas"), {
  inset: () => PHONE.matches ? 0 : byId("detail").offsetWidth,
  label: ({ name }) => name[state.language === "id" ? 0 : 1],
  onPick: (product) => { Object.assign(state, { product, pair: null, expanded: false, origin: null }); update(); remember(); showPlan(); },
});
Object.assign(state, readAddress(location.hash));
drawTexts();
update();
document.addEventListener("click", choose);
// Pointing at a pair in the list shows its route alone.
for (const [type, active] of [["pointerover", true], ["pointerout", false], ["focusin", true], ["focusout", false]]) {
  byId("detail").addEventListener(type, ({ target }) => {
    const row = target.closest(".pairs [data-pair]");
    if (row) shop.emphasize(active ? PAIRS[row.dataset.pair] : null);
  });
}
// The link must not replace the selection that is stored in the address.
byId("skip").addEventListener("click", (event) => { event.preventDefault(); byId("directory").scrollIntoView(); byId("directory").focus({ preventScroll: true }); });
document.addEventListener("keydown", ({ key }) => { if (key === "Escape" && (state.pair !== null || state.product)) goBack(); });
PHONE.addEventListener("change", drawHint);
addEventListener("popstate", (event) => { Object.assign(state, readAddress(location.hash), event.state); update(); });
