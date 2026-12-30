const FLOOR = { width: 27.5, depth: 17.5 };
const SHELF = { depth: 0.9, height: 0.5 };
const COLORS = { ink: "#161817", yellow: "#FFCF24", ground: "#FFFFFF", slab: "#E8EAE9", floor: "#F8F9F8", tile: "#EDEFEE", wall: "#FBFCFB", wallShade: "#EEF0EF" };
// Muted coats keep the attention on the yellow routes.
const CLOTHES = ["#161817", "#5B615E", "#33383A", "#8C9390"];
const SKIN = ["#F2C7A5", "#C98D63", "#8A5A3C", "#E3AE86"];
const CELL = 0.5;
// The viewing angle is steep enough to keep the aisles visible behind the shelves.
const TILT = { side: Math.SQRT1_2, down: Math.SQRT1_2 * Math.sin(55 * Math.PI / 180), up: Math.cos(55 * Math.PI / 180) };
// Below this scale, products on a phone are too close together for a fingertip.
const TOUCH_SCALE = 34;
// Names fit beside the products from this scale.
const NAME_SCALE = 47;
const calm = matchMedia("(prefers-reduced-motion: reduce)");

/** Project a floor position and height to flat plan units. */
function project(x, y, z = 0) {
  return [(x - y) * TILT.side, (x + y) * TILT.down - z * TILT.up];
}

/** Slow down towards the end of a movement. */
function easeOut(progress) {
  return 1 - (1 - Math.min(1, Math.max(0, progress))) ** 4;
}

/** Darken or lighten a hex colour; negative amounts darken it. */
function shade(color, amount) {
  const target = amount < 0 ? 0 : 255;
  return "#" + [1, 3, 5].map((at) => Math.round(parseInt(color.slice(at, at + 2), 16) * (1 - Math.abs(amount)) + target * Math.abs(amount)).toString(16).padStart(2, "0")).join("");
}

/** Return the floor rectangle that a department's shelf occupies. */
function footprint({ x, y, axis, length }) {
  return axis === "x" ? { x, y, w: length, d: SHELF.depth } : { x, y, w: SHELF.depth, d: length };
}

const COUNTER = { x: 12, y: 15.9, w: 4.2, d: 0.9 };
const DOOR = { from: 20.6, to: 24 };

/** Find walking routes between products along the aisles. */
class Walkways {
  /** Mark every floor cell that a shelf, the counter, or a wall blocks. */
  constructor() {
    this.columns = FLOOR.width / CELL;
    this.rows = Math.floor(FLOOR.depth / CELL);
    const blocks = [...DEPARTMENTS.map(footprint), COUNTER];
    const fronts = DEPARTMENTS.filter(({ axis }) => axis === "x").map(({ y }) => y + SHELF.depth);
    this.cost = new Int32Array(this.columns * this.rows);
    for (let row = 0; row < this.rows; row++) {
      for (let column = 0; column < this.columns; column++) {
        const x = (column + 0.5) * CELL, y = (row + 0.5) * CELL;
        const blocked = x < 0.4 || y < 0.4 || x > FLOOR.width - 0.4 || blocks.some((b) => x > b.x - 0.25 && x < b.x + b.w + 0.25 && y > b.y - 0.2 && y < b.y + b.d + 0.2);
        // This lane stays visible behind the next shelf and leaves room for the floor names.
        const visible = fronts.some((front) => y > front + 0.55 && y < front + 1.3);
        this.cost[row * this.columns + column] = blocked ? 0 : visible ? 4 : 7;
      }
    }
    this.used = new Int32Array(this.cost.length);
  }

  /** Forget earlier routes so that a new selection starts with empty aisles. */
  clear() {
    this.used.fill(0);
  }

  /** Return the open cell in front of a product. */
  entrance(product) {
    const sideways = DEPARTMENTS.find(({ id }) => id === product.department).axis === "y";
    let [x, y] = sideways ? [product.x + 0.85, product.y] : [product.x, product.y + 0.85];
    for (let step = 0; step < 6; step++) {
      const cell = Math.floor(y / CELL) * this.columns + Math.floor(x / CELL);
      if (this.cost[cell]) return cell;
      if (sideways) x += CELL / 2; else y += CELL / 2;
    }
    return 0;
  }

  /** Return the cheapest route between two products as smoothed floor points. */
  route(from, to) {
    const start = this.entrance(from), goal = this.entrance(to);
    const moves = [1, this.columns, -1, -this.columns];
    const best = new Int32Array(this.cost.length * 4).fill(1e9), previous = new Int32Array(this.cost.length * 4).fill(-1);
    const queue = [[]];
    for (let direction = 0; direction < 4; direction++) {
      best[start * 4 + direction] = 0;
      queue[0].push(start * 4 + direction);
    }
    let end = -1;
    for (let total = 0; total < queue.length && end < 0; total++) {
      for (const state of queue[total] ?? []) {
        if (best[state] !== total) continue;
        const cell = state >> 2, direction = state & 3;
        if (cell === goal) { end = state; break; }
        for (let turn = 0; turn < 4; turn++) {
          const next = cell + moves[turn];
          if (!this.cost[next] || (turn + 2) % 4 === direction) continue;
          const sum = total + this.cost[next] + this.used[next] * 3 + (turn === direction ? 0 : 9);
          if (sum >= best[next * 4 + turn]) continue;
          best[next * 4 + turn] = sum;
          previous[next * 4 + turn] = state;
          (queue[sum] ??= []).push(next * 4 + turn);
        }
      }
    }
    const cells = [];
    for (let state = end; state >= 0; state = previous[state]) cells.unshift(state >> 2);
    cells.forEach((cell) => { this.used[cell]++; });
    const points = cells.map((cell) => [(cell % this.columns + 0.5) * CELL, (Math.floor(cell / this.columns) + 0.5) * CELL]);
    return smooth([[from.x, from.y], ...points, [to.x, to.y]]);
  }
}

/** Round the corners of a route and sample it at even distances. */
function smooth(points) {
  let line = points;
  for (let pass = 0; pass < 3; pass++) {
    line = line.flatMap((point, at) => {
      if (at === line.length - 1) return [point];
      const next = line[at + 1], mix = (share) => [point[0] + (next[0] - point[0]) * share, point[1] + (next[1] - point[1]) * share];
      return at === 0 ? [point, mix(0.75)] : at === line.length - 2 ? [mix(0.25)] : [mix(0.25), mix(0.75)];
    });
  }
  const lengths = [0];
  for (let at = 1; at < line.length; at++) lengths.push(lengths[at - 1] + Math.hypot(line[at][0] - line[at - 1][0], line[at][1] - line[at - 1][1]));
  return { line, lengths, length: lengths.at(-1) };
}

/** Return the position on a route at a distance from its start. */
function along({ line, lengths }, distance) {
  let low = 0, high = lengths.length - 1;
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    if (lengths[middle] <= distance) low = middle; else high = middle;
  }
  const share = (distance - lengths[low]) / (lengths[high] - lengths[low] || 1);
  return line[low].map((value, axis) => value + (line[high][axis] - value) * share);
}

/** Draw a pictogram with a white outline so that it reads on every shelf colour. */
function makeSprite(product, done) {
  const size = 176, sprite = document.createElement("canvas"), image = new Image();
  sprite.width = sprite.height = size;
  image.onload = () => {
    const brush = sprite.getContext("2d");
    for (let step = 0; step < 24; step++) {
      const angle = step / 24 * Math.PI * 2;
      brush.drawImage(image, Math.cos(angle) * 7, Math.sin(angle) * 7, size, size);
    }
    brush.globalCompositeOperation = "source-in";
    brush.fillStyle = "#fff";
    brush.fillRect(0, 0, size, size);
    brush.globalCompositeOperation = "source-over";
    brush.drawImage(image, 0, 0, size, size);
    done();
  };
  const art = product.art.replaceAll("currentColor", product.color).replaceAll("var(--k)", "#fff");
  image.src = `data:image/svg+xml,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" viewBox="-4 -4 56 56">${art}</svg>`)}`;
  return sprite;
}

/** The furnished shop: draws the plan, moves the camera, and walks the shoppers. */
class Shop {
  /** Prepare the scene on a canvas, report clicks through onPick, and keep the shop clear of the text column that inset measures. */
  constructor(canvas, { onPick, label, inset }) {
    Object.assign(this, { canvas, onPick, label, inset, dim: 0, emphasis: null, brush: canvas.getContext("2d"), walkways: new Walkways(), routes: [], leaving: [], pins: [], hovered: null, visible: true });
    this.camera = { x: 0, y: 0, scale: 0 };
    this.goal = { ...this.camera };
    this.move = null;
    this.products = PRODUCTS.map((product) => ({ ...product, sprite: makeSprite(product, () => this.wake()) }));
    this.byId = Object.fromEntries(this.products.map((product) => [product.id, product]));
    const depths = [...new Set(DEPARTMENTS.filter(({ axis }) => axis === "x").map(({ y }) => y))].sort((a, b) => a - b);
    this.rows = [DEPARTMENTS.filter(({ axis }) => axis === "y"), ...depths.map((depth) => DEPARTMENTS.filter(({ axis, y }) => axis === "x" && y === depth))];
    this.back = [...this.products].sort((a, b) => a.x + a.y - b.x - b.y);
    new ResizeObserver(() => this.resize()).observe(canvas);
    new IntersectionObserver(([entry]) => { this.visible = entry.isIntersecting; this.wake(); }).observe(canvas);
    this.listen();
    document.fonts.ready.then(() => this.wake());
  }

  /** Match the canvas to its box and frame the current selection again. */
  resize() {
    const { width, height } = this.canvas.getBoundingClientRect();
    if (!width || !height) return;
    this.width = width;
    this.height = height;
    this.density = Math.min(2, devicePixelRatio || 1);
    this.canvas.width = Math.round(width * this.density);
    this.canvas.height = Math.round(height * this.density);
    this.frame(true);
  }

  /** Return the camera that shows the whole shop. */
  overview() {
    const left = project(0, FLOOR.depth)[0], right = project(FLOOR.width, 0)[0];
    const top = project(0, 0, 3.4)[1], bottom = project(FLOOR.width, FLOOR.depth)[1];
    // The headroom keeps stacked name pins inside the canvas.
    const headroom = 34, inset = this.inset(), scale = Math.min((this.width - inset) / (right - left + 1.6), (this.height - headroom) / (bottom - top + 1.6));
    return { x: (left + right) / 2 - inset / 2 / scale, y: (top + bottom) / 2 - headroom / 2 / scale, scale };
  }

  /** Aim the camera at the shop or at the selected products. */
  frame(jump = false) {
    if (!this.width) return;
    const whole = this.overview();
    this.fit = whole.scale;
    let goal = whole;
    const narrow = this.width < 620;
    // On wide screens the whole shop stays visible, and the other shelves fade instead.
    if (narrow) {
      const spots = this.routes.flatMap(({ path }) => path.line.map(([x, y]) => project(x, y)));
      if (spots.length) {
        const xs = spots.map(([x]) => x), ys = spots.map(([, y]) => y);
        const [left, right, top, bottom] = [Math.min(...xs) - 2.6, Math.max(...xs) + 2.6, Math.min(...ys) - 4, Math.max(...ys) + 1.6];
        const scale = Math.min(this.width / (right - left), this.height / (bottom - top), whole.scale * (narrow ? 3.4 : 2.1));
        goal = { x: (left + right) / 2, y: (top + bottom) / 2, scale: Math.max(scale, narrow ? 19 : whole.scale) };
      }
    }
    this.fly(goal, jump);
  }

  /** Move the camera smoothly, or at once when motion is reduced. */
  fly(goal, jump = false) {
    this.goal = goal;
    if (jump || calm.matches || !this.camera.scale) {
      this.camera = { ...goal };
      this.move = null;
    } else {
      this.move = { from: { ...this.camera }, start: performance.now() };
    }
    // The text beside the shop needs a background once the shop can pass under it.
    const whole = this.overview();
    this.canvas.closest(".shop").classList.toggle("moved", goal.scale > whole.scale * 1.02 || Math.hypot(goal.x - whole.x, goal.y - whole.y) * whole.scale > 12);
    this.placePins();
    this.wake();
  }

  /** Zoom around the open pair or product, or around the centre of the area beside the text column. */
  zoom(factor) {
    const scale = Math.min(this.fit * 4, Math.max(this.fit * 0.9, this.goal.scale * factor)), offset = this.inset() / 2;
    const spots = this.close && factor > 1 && !this.canvas.closest(".shop").classList.contains("moved") ? this.routes.flatMap(({ path }) => path.line.map(([x, y]) => project(x, y))) : [];
    if (spots.length) {
      const [xs, ys] = [spots.map(([x]) => x), spots.map(([, y]) => y)];
      this.fly({ x: (Math.min(...xs) + Math.max(...xs)) / 2 - offset / scale, y: (Math.min(...ys) + Math.max(...ys)) / 2, scale });
      return;
    }
    this.fly({ x: this.goal.x + offset / this.goal.scale - offset / scale, y: this.goal.y, scale });
  }

  /** Move closer to a tapped spot so that the products can be told apart. */
  approach(clientX, clientY) {
    const box = this.canvas.getBoundingClientRect();
    this.fly({
      x: this.camera.x + (clientX - box.left - this.width / 2) / this.camera.scale,
      y: this.camera.y + (clientY - box.top - this.height / 2) / this.camera.scale,
      scale: NAME_SCALE + 6,
    });
  }

  /** Show walking routes for the given pairs and move the camera to them when asked. */
  show(pairs, { close = false, lone = null } = {}) {
    const now = performance.now();
    this.leaving = this.routes.map((route) => ({ ...route, left: now }));
    this.walkways.clear();
    this.close = close;
    this.emphasis = null;
    this.routes = pairs.map(({ first, second, support, status }, index) => {
      const path = this.walkways.route(this.byId[first], this.byId[second]);
      const count = status ? Math.max(1, Math.round(support * 100)) : 0;
      const people = Array.from({ length: count }, (_, person) => {
        const luck = Math.abs(Math.sin((index + 1) * 91.7 + person * 47.3)) % 1;
        return { phase: (person + luck * 0.6) / count * 2, side: (luck - 0.5) * 0.5, pace: 0.75 + luck * 0.45, coat: CLOTHES[(person * 3 + index) % CLOTHES.length], skin: SKIN[(person + index * 2) % SKIN.length] };
      });
      return { first, second, support, status, path, people, start: now + index * 70 };
    });
    this.active = new Set(pairs.flatMap(({ first, second }) => [first, second]).concat(lone ?? []));
    this.frame();
  }

  /** Stack the name pins so that they do not cover each other. */
  placePins() {
    if (!this.goal.scale) return;
    this.brush.font = '600 14px "Figtree", sans-serif';
    const placed = [];
    this.pins = this.back.filter(({ id }) => this.active?.has(id)).reverse().map((product) => {
      const text = this.label(product), width = this.brush.measureText(text).width + 20;
      const [x, y] = this.toScreen(...project(product.x, product.y, SHELF.height), this.goal);
      let lift = this.goal.scale * 1.35 + 12;
      const box = () => ({ left: x - width / 2 - 3, right: x + width / 2 + 3, top: y - lift - 29, bottom: y - lift + 3 });
      const clash = () => placed.find((other) => box().left < other.right && box().right > other.left && box().top < other.bottom && box().bottom > other.top);
      for (let other = clash(); other; other = clash()) lift = y - other.top + 4;
      placed.push(box());
      return { product, text, width, lift };
    }).reverse();
  }

  /** Convert plan units to canvas pixels. */
  toScreen(x, y, camera = this.camera) {
    return [(x - camera.x) * camera.scale + this.width / 2, (y - camera.y) * camera.scale + this.height / 2];
  }

  /** Find the product under a pointer position. */
  productAt(clientX, clientY) {
    const box = this.canvas.getBoundingClientRect(), [px, py] = [clientX - box.left, clientY - box.top];
    const pin = this.pins.findLast(({ product, width, lift }) => {
      const [x, y] = this.toScreen(...project(product.x, product.y, SHELF.height));
      return Math.abs(px - x) < width / 2 && py > y - lift - 26 && py < y - lift;
    });
    if (pin) return pin.product;
    let nearest = null, shortest = Math.max(15, this.camera.scale * 0.62);
    for (const product of this.products) {
      const [x, y] = this.toScreen(...project(product.x, product.y, SHELF.height));
      const distance = Math.hypot(px - x, py - y + this.camera.scale * 0.45);
      if (distance < shortest) [nearest, shortest] = [product, distance];
    }
    return nearest;
  }

  /** Connect dragging, pinching, hovering, and clicking. */
  listen() {
    const touches = new Map();
    let travelled = 0, spread = 0;
    this.canvas.addEventListener("pointerdown", (event) => {
      touches.set(event.pointerId, event);
      travelled = 0;
      spread = 0;
    });
    this.canvas.addEventListener("pointermove", (event) => {
      const last = touches.get(event.pointerId);
      if (!last) {
        this.hover(event.pointerType === "mouse" ? this.productAt(event.clientX, event.clientY) : null);
        return;
      }
      const [dx, dy] = [event.clientX - last.clientX, event.clientY - last.clientY];
      travelled += Math.hypot(dx, dy);
      touches.set(event.pointerId, event);
      if (travelled < 5) return;
      this.canvas.setPointerCapture(event.pointerId);
      const goal = { ...this.camera };
      goal.x -= dx / goal.scale / touches.size;
      goal.y -= dy / goal.scale / touches.size;
      if (touches.size === 2) {
        const [one, two] = [...touches.values()], distance = Math.hypot(one.clientX - two.clientX, one.clientY - two.clientY);
        if (spread) goal.scale = Math.min(this.fit * 5, Math.max(this.fit * 0.9, goal.scale * distance / spread));
        spread = distance;
      }
      const [left, right] = [project(0, FLOOR.depth)[0], project(FLOOR.width, 0)[0]], bottom = project(FLOOR.width, FLOOR.depth)[1];
      goal.x = Math.min(right, Math.max(left, goal.x));
      goal.y = Math.min(bottom, Math.max(-2, goal.y));
      this.fly(goal, true);
    });
    const release = (event) => {
      if (touches.delete(event.pointerId) && event.type === "pointerup" && travelled < 5) {
        if (event.pointerType === "touch" && this.goal.scale < TOUCH_SCALE) {
          this.approach(event.clientX, event.clientY);
          return;
        }
        const product = this.productAt(event.clientX, event.clientY);
        if (product) this.onPick(product.id);
      }
    };
    this.canvas.addEventListener("pointerup", release);
    this.canvas.addEventListener("pointercancel", release);
    this.canvas.addEventListener("pointerleave", () => this.hover(null));
    // Plain scrolling belongs to the page, so only a pinch or Ctrl zooms the plan.
    this.canvas.addEventListener("wheel", (event) => {
      if (!event.ctrlKey) return;
      event.preventDefault();
      const scale = Math.min(this.fit * 5, Math.max(this.fit * 0.9, this.camera.scale * Math.exp(-event.deltaY * 0.01)));
      this.fly({ ...this.camera, scale }, true);
    }, { passive: false });
  }

  /** Fade every route except the one between the given products. */
  emphasize(pair) {
    this.emphasis = pair;
    this.wake();
  }

  /** Tell whether an emphasized pair pushes these products into the background. */
  isFaded(...products) {
    return this.emphasis !== null && products.some((id) => id !== this.emphasis.first && id !== this.emphasis.second);
  }

  /** Name the product under the mouse. */
  hover(product) {
    if (product === this.hovered) return;
    this.hovered = product;
    this.canvas.style.cursor = product ? "pointer" : "grab";
    this.wake();
  }

  /** Request a frame unless one is already waiting. */
  wake() {
    if (this.waiting || !this.visible) return;
    this.waiting = true;
    requestAnimationFrame((now) => {
      this.waiting = false;
      this.draw(now);
      if (!calm.matches && (this.move || this.routes.length || this.dim !== (this.close ? 1 : 0))) this.wake();
    });
  }

  /** Fill a polygon given as floor positions with heights. */
  face(points, color) {
    this.brush.beginPath();
    points.forEach(([x, y, z = 0], at) => this.brush[at ? "lineTo" : "moveTo"](...project(x, y, z)));
    this.brush.closePath();
    this.brush.fillStyle = color;
    this.brush.fill();
  }

  /** Draw a box with a top and the two sides that face the visitor. */
  block({ x, y, w, d }, from, to, color, top = shade(color, 0.28)) {
    this.face([[x, y + d, from], [x + w, y + d, from], [x + w, y + d, to], [x, y + d, to]], color);
    this.face([[x + w, y, from], [x + w, y + d, from], [x + w, y + d, to], [x + w, y, to]], shade(color, -0.22));
    this.face([[x, y, to], [x + w, y, to], [x + w, y + d, to], [x, y + d, to]], top);
  }

  /** Draw a line through floor positions. */
  trace(points, color, width) {
    this.brush.beginPath();
    points.forEach(([x, y, z = 0], at) => this.brush[at ? "lineTo" : "moveTo"](...project(x, y, z)));
    this.brush.strokeStyle = color;
    this.brush.lineWidth = width;
    this.brush.stroke();
  }

  /** Draw the pavement, floor, walls, windows, and door. */
  drawBuilding() {
    const { width: w, depth: d } = FLOOR, wall = 0.35, high = 2.7;
    this.face([[-0.5, -0.5], [w + 1.1, -0.5], [w + 1.1, d + 1.1], [-0.5, d + 1.1]], COLORS.slab);
    this.face([[0, 0], [w, 0], [w, d], [0, d]], COLORS.floor);
    for (let x = 0; x < w; x++) for (let y = x % 2; y < d; y += 2) this.face([[x, y], [x + 1, y], [x + 1, Math.min(d, y + 1)], [x, Math.min(d, y + 1)]], COLORS.tile);
    this.face([[0, 0], [0, d], [0, d, high], [0, 0, high]], COLORS.wallShade);
    this.face([[0, 0], [w, 0], [w, 0, high], [0, 0, high]], COLORS.wall);
    for (let y = 2.2; y < d - 2; y += 3.3) {
      this.face([[0, y, 1.25], [0, y + 2.3, 1.25], [0, y + 2.3, 2.3], [0, y, 2.3]], COLORS.ink);
      this.face([[0, y + 0.1, 1.32], [0, y + 1.1, 1.32], [0, y + 1.1, 2.23], [0, y + 0.1, 2.23]], "#D5E3EA");
      this.face([[0, y + 1.2, 1.32], [0, y + 2.2, 1.32], [0, y + 2.2, 2.23], [0, y + 1.2, 2.23]], "#E3EDF2");
    }
    for (let flag = 0; flag < 31; flag++) {
      const x = 0.5 + flag * 0.88;
      this.face([[x, 0, 2.5], [x + 0.72, 0, 2.5], [x + 0.36, 0, 1.75]], DEPARTMENTS[flag % DEPARTMENTS.length].color);
    }
    this.trace([[0.2, 0, 2.5], [w - 0.2, 0, 2.5]], COLORS.ink, 0.05);
    // Dark caps show where the plan cuts through the walls.
    this.face([[-wall, -wall, high], [w, -wall, high], [w, 0, high], [0, 0, high], [0, d, high], [-wall, d, high]], COLORS.ink);
    this.face([[w, -wall], [w, 0], [w, 0, high], [w, -wall, high]], shade(COLORS.ink, 0.2));
    this.face([[-wall, d], [0, d], [0, d, high], [-wall, d, high]], shade(COLORS.ink, 0.12));
    this.face([[21.2, d + 0.4], [23.4, d + 0.4], [23.4, d + 1.05], [21.2, d + 1.05]], "#8C9390");
  }

  /** Draw the low front walls and the door leaf over everything behind them. */
  drawFront() {
    const { width: w, depth: d } = FLOOR, thick = 0.3;
    this.block({ x: w, y: 0, w: thick, d: d + thick }, 0, 0.22, COLORS.ink, COLORS.ink);
    this.block({ x: 0, y: d, w: DOOR.from, d: thick }, 0, 0.22, COLORS.ink, COLORS.ink);
    this.block({ x: DOOR.to, y: d, w: w - DOOR.to, d: thick }, 0, 0.22, COLORS.ink, COLORS.ink);
    const reach = (DOOR.to - DOOR.from) / 2;
    for (const [hinge, side] of [[DOOR.from, 1], [DOOR.to, -1]]) {
      const swing = Array.from({ length: 13 }, (_, step) => [hinge + side * reach * Math.sin(step / 12 * Math.PI / 2), d - reach * Math.cos(step / 12 * Math.PI / 2)]);
      this.trace(swing, COLORS.ink, 0.045);
      this.trace([[hinge, d], [hinge, d - reach]], COLORS.ink, 0.14);
    }
  }

  /** Write a department name on the floor in front of its shelf. */
  drawFloorName(department) {
    const { side: a, down: b } = TILT, brush = this.brush;
    brush.save();
    if (department.axis === "x") {
      const [x, y] = project(department.x + 0.1, department.y + SHELF.depth + 0.68);
      brush.transform(a, b, -a, b, x, y);
    } else {
      const [x, y] = project(department.x + SHELF.depth + 0.7, department.y + department.length - 0.1);
      brush.transform(a, -b, a, b, x, y);
    }
    brush.fillStyle = shade(department.color, -0.34 * (1 - this.dim) + 0.45 * this.dim > 0 ? 0.45 * this.dim : -0.34 * (1 - this.dim));
    brush.font = '700 0.66px "Figtree", sans-serif';
    // The pale edge keeps the name readable where a route passes under it.
    brush.strokeStyle = COLORS.floor;
    brush.lineWidth = 0.2;
    brush.strokeText(this.label(department), 0, 0);
    brush.fillText(this.label(department), 0, 0);
    brush.restore();
  }

  /** Name every product beside its shelf when the plan is close enough. */
  drawProductNames() {
    if (this.close || this.camera.scale < NAME_SCALE) return;
    const brush = this.brush;
    brush.font = '600 13px "Figtree", sans-serif';
    brush.textAlign = "right";
    brush.lineWidth = 4;
    brush.lineJoin = "round";
    brush.strokeStyle = COLORS.floor;
    brush.fillStyle = COLORS.ink;
    for (const product of this.products) {
      if (this.active?.has(product.id)) continue;
      const [x, y] = this.toScreen(...project(product.x, product.y, SHELF.height));
      if (x < -20 || x > this.width + 140 || y < -20 || y > this.height + 20) continue;
      const left = x - this.camera.scale * 0.42, base = y + this.camera.scale * 0.3;
      brush.strokeText(this.label(product), left, base);
      brush.fillText(this.label(product), left, base);
    }
    brush.textAlign = "start";
  }

  /** Draw a shelf with its shadow, trim, and dividers. */
  drawShelf(department) {
    const box = footprint(department), { x, y, w, d } = box, tall = SHELF.height, color = shade(department.color, 0.72 * this.dim);
    this.block(box, 0, tall, color);
    const pale = shade(color, 0.72), dark = shade(color, -0.28 * (1 - this.dim));
    if (department.axis === "x") {
      this.face([[x, y + d, tall - 0.1], [x + w, y + d, tall - 0.1], [x + w, y + d, tall], [x, y + d, tall]], pale);
      for (let at = x + 0.15; at < x + w - 0.2; at += 1.1) this.face([[at + 0.08, y + d, 0.08], [at + 1.02, y + d, 0.08], [at + 1.02, y + d, 0.32], [at + 0.08, y + d, 0.32]], dark);
    } else {
      this.face([[x + w, y, tall - 0.1], [x + w, y + d, tall - 0.1], [x + w, y + d, tall], [x + w, y, tall]], pale);
      for (let at = y + 0.15; at < y + d - 0.2; at += 1.05) this.face([[x + w, at + 0.08, 0.08], [x + w, at + 0.92, 0.08], [x + w, at + 0.92, 0.32], [x + w, at + 0.08, 0.32]], shade(color, -0.42 * (1 - this.dim)));
    }
  }

  /** Draw a route up to the length it has reached. */
  drawRoute(route, reached, opacity) {
    const { path, support, status } = route, brush = this.brush, width = 0.1 + support * 2.6;
    const points = path.line.filter((_, at) => path.lengths[at] <= path.length * reached);
    if (points.length < 2) return;
    brush.globalAlpha = opacity;
    if (status) {
      this.trace(points, COLORS.ink, width + 0.13);
      this.trace(points, status === 3 ? COLORS.yellow : "#fff", width);
    } else {
      brush.setLineDash([0.22, 0.26]);
      this.trace(points, COLORS.ink, 0.1);
      brush.setLineDash([]);
    }
    brush.globalAlpha = 1;
  }

  /** Draw one shopper with a coat, a head, and a basket. */
  drawPerson({ x, y, step, coat, skin, opacity }) {
    const brush = this.brush, [px, py] = project(x, y), bob = Math.abs(Math.sin(step * 5)) * 0.05, swing = Math.sin(step * 5) * 0.07;
    brush.globalAlpha = opacity;
    brush.fillStyle = "rgba(22,24,23,.22)";
    brush.beginPath();
    brush.ellipse(px, py, 0.24, 0.11, 0, 0, Math.PI * 2);
    brush.fill();
    brush.strokeStyle = COLORS.ink;
    brush.lineWidth = 0.1;
    brush.beginPath();
    brush.moveTo(px - 0.07, py - 0.24);
    brush.lineTo(px - 0.07 + swing, py - 0.02);
    brush.moveTo(px + 0.07, py - 0.24);
    brush.lineTo(px + 0.07 - swing, py - 0.02);
    brush.stroke();
    brush.fillStyle = coat;
    brush.beginPath();
    brush.roundRect(px - 0.18, py - 0.68 - bob, 0.36, 0.5, [0.16, 0.16, 0.05, 0.05]);
    brush.fill();
    brush.fillStyle = "#fff";
    brush.fillRect(px + 0.1, py - 0.4 - bob, 0.17, 0.13);
    brush.fillStyle = skin;
    brush.beginPath();
    brush.arc(px, py - 0.8 - bob, 0.145, 0, Math.PI * 2);
    brush.fill();
    brush.fillStyle = COLORS.ink;
    brush.beginPath();
    brush.arc(px, py - 0.83 - bob, 0.15, Math.PI, Math.PI * 2);
    brush.fill();
    brush.globalAlpha = 1;
  }

  /** Return where every shopper stands at this moment. */
  shoppers(now) {
    return this.routes.flatMap((route) => {
      const arrived = calm.matches ? 1 : easeOut((now - route.start - 350) / 900);
      if (arrived <= 0) return [];
      return route.people.map((person) => {
        const step = calm.matches ? 0 : now / 1000 * person.pace, length = route.path.length;
        const turn = (person.phase + step / length) % 2, share = turn < 1 ? turn : 2 - turn;
        // Shoppers stay in the aisle and never climb onto the shelf.
        const [x, y] = along(route.path, Math.min(length - 0.75, Math.max(0.75, share * length)));
        return { ...person, x: x + person.side * 0.5, y: y + person.side * 0.5, step, opacity: arrived * (this.isFaded(route.first, route.second) ? 0.14 : 1) };
      });
    }).sort((a, b) => a.x + a.y - b.x - b.y);
  }

  /** Draw a product standing on its shelf. */
  drawProduct(product) {
    const [x, y] = project(product.x, product.y, SHELF.height), picked = this.active?.has(product.id) && !this.isFaded(product.id), size = picked ? 1.45 : product === this.hovered ? 1.3 : 1.08;
    if (picked) {
      this.brush.fillStyle = COLORS.yellow;
      this.brush.beginPath();
      this.brush.ellipse(x, y, 0.52, 0.4, 0, 0, Math.PI * 2);
      this.brush.fill();
    }
    this.brush.globalAlpha = picked || product === this.hovered ? 1 : 1 - 0.72 * this.dim;
    this.brush.drawImage(product.sprite, x - size / 2, y - size * 0.93 + 0.12, size, size);
    this.brush.globalAlpha = 1;
  }

  /** Draw the counter with its till. */
  drawCounter() {
    this.block(COUNTER, 0, 0.62, "#EFF1F0", "#FFFFFF");
    this.face([[COUNTER.x, COUNTER.y + COUNTER.d, 0], [COUNTER.x + COUNTER.w, COUNTER.y + COUNTER.d, 0], [COUNTER.x + COUNTER.w, COUNTER.y + COUNTER.d, 0.14], [COUNTER.x, COUNTER.y + COUNTER.d, 0.14]], COLORS.ink);
    this.block({ x: COUNTER.x + 0.5, y: COUNTER.y + 0.2, w: 0.75, d: 0.5 }, 0.62, 0.86, COLORS.ink);
    this.block({ x: COUNTER.x + 0.6, y: COUNTER.y + 0.2, w: 0.5, d: 0.12 }, 0.86, 1.25, "#4A504D");
  }

  /** Draw name pins at a constant text size. */
  drawPins(now) {
    const brush = this.brush;
    const pins = [...this.pins];
    if (this.hovered && !this.active?.has(this.hovered.id)) {
      brush.font = '600 14px "Figtree", sans-serif';
      const text = this.label(this.hovered);
      pins.push({ product: this.hovered, text, width: brush.measureText(text).width + 20, lift: this.camera.scale * 1.2 + 10, quick: true });
    }
    for (const { product, text, width, lift, quick } of pins) {
      const route = this.routes.find(({ first, second }) => first === product.id || second === product.id);
      const shown = quick || calm.matches ? 1 : easeOut((now - (route?.start ?? 0)) / 500);
      const [x, y] = this.toScreen(...project(product.x, product.y, SHELF.height)), top = y - lift * (0.6 + 0.4 * shown);
      brush.globalAlpha = shown * (!quick && this.isFaded(product.id) ? 0 : 1);
      brush.strokeStyle = COLORS.ink;
      brush.lineWidth = 2;
      brush.beginPath();
      brush.moveTo(x, y - this.camera.scale * 1.25);
      brush.lineTo(x, top);
      brush.stroke();
      brush.fillStyle = quick ? "#fff" : COLORS.ink;
      brush.beginPath();
      brush.roundRect(x - width / 2, top - 26, width, 26, 6);
      brush.fill();
      brush.fillStyle = quick ? COLORS.ink : "#fff";
      brush.font = '600 14px "Figtree", sans-serif';
      brush.textAlign = "center";
      brush.textBaseline = "middle";
      brush.fillText(text, x, top - 12.5);
      brush.globalAlpha = 1;
    }
    brush.textAlign = "start";
    brush.textBaseline = "alphabetic";
  }

  /** Draw one complete frame. */
  draw(now) {
    if (!this.width) return;
    if (this.move) {
      const progress = (now - this.move.start) / 1100, share = easeOut(progress);
      for (const key of ["x", "y", "scale"]) this.camera[key] = this.move.from[key] + (this.goal[key] - this.move.from[key]) * share;
      if (progress >= 1) this.move = null;
    }
    // Ease the other shelves into the background while a pair or product is open.
    const target = this.close ? 1 : 0;
    this.dim = calm.matches || Math.abs(target - this.dim) < 0.01 ? target : this.dim + (target - this.dim) * 0.12;
    const { brush, camera, density } = this;
    brush.setTransform(density, 0, 0, density, 0, 0);
    brush.fillStyle = COLORS.ground;
    brush.fillRect(0, 0, this.width, this.height);
    brush.setTransform(density * camera.scale, 0, 0, density * camera.scale, density * (this.width / 2 - camera.x * camera.scale), density * (this.height / 2 - camera.y * camera.scale));
    brush.lineCap = brush.lineJoin = "round";
    this.drawBuilding();
    for (const department of DEPARTMENTS) {
      const { x, y, w, d } = footprint(department);
      this.face([[x, y], [x + w + 0.25, y], [x + w + 0.25, y + d + 0.3], [x, y + d + 0.3]], "rgba(22,24,23,.13)");
    }
    this.leaving = this.leaving.filter(({ left }) => now - left < 260 && !calm.matches);
    for (const route of this.leaving) this.drawRoute(route, 1, 1 - (now - route.left) / 260);
    for (const route of this.routes) this.drawRoute(route, calm.matches ? 1 : easeOut((now - route.start) / 1300), this.isFaded(route.first, route.second) ? 0.14 : 1);
    for (const department of DEPARTMENTS) this.drawFloorName(department);
    const people = this.shoppers(now);
    // Shoppers behind a shelf are drawn before it, and shoppers in front are drawn after it.
    const walkUntil = (limit) => { const waiting = people.filter((person) => !person.drawn && person.y < limit); waiting.forEach((person) => { person.drawn = true; this.drawPerson(person); }); };
    for (const row of this.rows) {
      if (row[0].axis === "x") walkUntil(row[0].y);
      row.forEach((department) => this.drawShelf(department));
      this.back.filter(({ department }) => row.some(({ id }) => id === department)).forEach((product) => this.drawProduct(product));
    }
    walkUntil(COUNTER.y);
    this.drawCounter();
    walkUntil(Infinity);
    this.drawFront();
    brush.setTransform(density, 0, 0, density, 0, 0);
    this.drawProductNames();
    this.drawPins(now);
  }
}
