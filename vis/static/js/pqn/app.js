// Page "PQN Algorithm": state machine of the step-by-step visualization.
import { $, el, api, Clock, tex, texText, fmt, sleep, clamp, toast } from "../common.js";
import { Overlay } from "../scene.js";
import { Network } from "./network.js";
import { ExploreStage } from "./explore.js";
import { LambdaStage } from "./lambda.js";
import { TrainStage } from "./train.js";

const STAGES = ["explore", "lambda", "train"];
const STAGE_NAMES = { explore: "Exploration", lambda: "λ-Return", train: "Training" };
const COLLAPSED_W = 52, GAP = 10;

class App {
  async init() {
    const veil = $("#veil");
    try {
      const conf = await api("/api/config");
      this.cfg = conf.pqn;
      Clock.base = this.cfg.animation_ms;
      this.buildLeft();
      $("#veil-text").textContent = "Creating Vis_PQN (environments + Q-network) …";
      this.meta = await api("/api/vis/reset", {});
    } catch (e) {
      $("#veil-text").innerHTML = `Could not initialise the visualization.<pre>${(e.trace || e.message || e).toString()}</pre>`;
      $("#veil .spinner").style.display = "none";
      return;
    }
    this.S = { stage: "explore", phase: "start", t: 0, epoch: 0, mb: -1, ended: false, episode: 1, step: 0, eps: this.meta.epsilon_start, updates: 0 };
    this.D = this.newData();
    this.buffer = null;
    this.busy = false;
    this.fast = false;

    this.right = $("#right");
    this.stagesEl = $("#stages");
    this.overlay = new Overlay(this.right);
    this.overlay.clipFn = (rel) => this.clipRects(rel);
    this.net = new Network($("#net-area"), this.meta);
    this.columns = {};
    for (const s of STAGES) this.columns[s] = this.stagesEl.querySelector(`.stage[data-stage="${s}"]`);
    this.stages = {
      explore: new ExploreStage(this, this.columns.explore),
      lambda: new LambdaStage(this, this.columns.lambda),
      train: new TrainStage(this, this.columns.train),
    };
    this.layoutStages();
    this.switchStage("explore");
    this.stages.explore.reset();
    this.renderHyper();
    this.bindControls();
    window.addEventListener("resize", () => { clearTimeout(this._rz); this._rz = setTimeout(() => this.onResize(), 150); });
    this.updateUI();
    veil.classList.add("hidden");
  }

  newData() {
    return { ep: this.S ? this.S.episode : 1, states: [], done: [], q: [], greedy: [], random: [], actions: [], source: [], rewards: [], eps: [], terminated: [], returns: [], lam: [], epoch: null, it: null };
  }

  // ---------------------------------------------------------------------------------------------- left side
  buildLeft() {
    const c = this.cfg.citation;
    $("#title").textContent = c.title;
    $("#cite").innerHTML = "";
    $("#cite").append(c.text, el("br"), el("a", { href: c.url, target: "_blank", rel: "noopener", text: c.url }));
    $("#algo-title").innerHTML = texText(this.cfg.algorithm_title);
    const lines = $("#algo-lines");
    lines.innerHTML = "";
    this.cfg.algorithm_lines.forEach(([indent, text], i) => {
      lines.append(el("div", { class: "algo-line", "data-line": i + 1 },
        el("span", { class: "no", text: `${i + 1}:` }),
        el("span", { class: "txt", style: { paddingLeft: `${indent * 1.35}em` }, html: texText(text) })));
    });
  }

  highlightAlgo(key) {
    const hl = $("#algo-hl");
    const nums = this.cfg.algorithm_highlight[key] || [];
    document.querySelectorAll(".algo-line").forEach((l) => l.classList.toggle("on", nums.includes(+l.dataset.line)));
    if (!nums.length) { hl.style.opacity = 0; return; }
    const first = document.querySelector(`.algo-line[data-line="${Math.min(...nums)}"]`);
    const last = document.querySelector(`.algo-line[data-line="${Math.max(...nums)}"]`);
    if (!first || !last) return;
    hl.style.top = `${first.offsetTop - 3}px`;
    hl.style.height = `${last.offsetTop + last.offsetHeight - first.offsetTop + 6}px`;
    hl.style.opacity = 1;
  }

  renderHyper() {
    const m = this.meta;
    $("#hyper").innerHTML = `${tex(`I = ${m.num_envs}`)} envs, ${tex(`T = ${m.timesteps}`)} steps, ${m.num_epochs} epochs × ${m.num_minibatches} minibatches<br>`
      + `${tex(`\\gamma = ${m.gamma}`)}, ${tex(`\\lambda = ${m.lambda_return}`)}, ${tex(`\\alpha = ${m.learning_rate}`)}, device ${m.device}`;
  }

  // ------------------------------------------------------------------------------------------------ layout
  stageSize() {
    const total = this.stagesEl.clientWidth;
    return { w: total - 2 * COLLAPSED_W - 2 * GAP - 3, h: this.stagesEl.clientHeight - 3 };
  }

  layoutStages() {
    const { w, h } = this.stageSize();
    for (const s of STAGES) this.stages[s].layout(w, h);
  }

  onResize() {
    const { w, h } = this.stageSize();
    // The chain stages keep their geometry (they scroll), training re-layouts its columns.
    for (const s of STAGES) this.stages[s].body.style.width = `${w}px`;
    this.stages.train.layout(w, h);
  }

  switchStage(stage) {
    this.S.stage = stage;
    const idx = STAGES.indexOf(stage);
    STAGES.forEach((s, i) => {
      this.columns[s].classList.toggle("active", s === stage);
      this.columns[s].classList.toggle("done", i < idx);
    });
    this.overlay.clear();
  }

  laneY(j) { return this.stagesEl.offsetTop - 14 - 12 * j; }

  clipRects(rel) {
    const s = rel(this.stagesEl);
    const top = { x: 0, y: 0, w: this.right.clientWidth, h: s.y + 2 };
    const st = this.stages[this.S.stage];
    const vp = rel(st.viewport || st.wrap);
    return [top, vp];
  }

  // -------------------------------------------------------------------------------------------- data flow
  async fetchBlock() { return api("/api/vis/next", {}); }
  async take() { if (this.buffer) { const b = this.buffer; this.buffer = null; return b; } return this.fetchBlock(); }
  async peek() { if (!this.buffer) this.buffer = await this.fetchBlock(); return this.buffer; }

  absorb(b) {
    const S = this.S, D = this.D;
    if (b.global_step !== undefined) S.step = b.global_step;
    if (b.epsilon !== undefined) S.eps = b.epsilon;
    if (b.updates !== undefined) S.updates = b.updates;
    if (b.type === "exploration") {
      const t = b.t;
      D.ep = b.episode;
      D.states[t] = b.states; D.states[t + 1] = b.next_states;
      D.done[t] = b.done; D.done[t + 1] = b.next_done;
      D.q[t] = b.q_values; D.greedy[t] = b.greedy_actions; D.random[t] = b.random_actions;
      D.actions[t] = b.actions; D.source[t] = b.source; D.rewards[t] = b.rewards; D.eps[t] = b.epsilon_used;
      D.terminated[t] = b.terminated;
    } else if (b.type === "lambda") {
      D.lam[b.t] = b; D.returns[b.t] = b.returns;
    } else if (b.type === "epoch") {
      D.epoch = b;
    } else if (b.type === "iteration") {
      D.it = b;
    }
  }

  isEnd(b) {
    if (b.type !== "end") return false;
    this.S.ended = true;
    this.overlay.clear();
    toast("The PQN generator has finished (total_timesteps reached).", "ok");
    return true;
  }

  go(phase) { this.S.phase = phase; }

  // ----------------------------------------------------------------------------------------- state machine
  async step() {
    const S = this.S, T = this.meta.timesteps;
    const Ex = this.stages.explore, La = this.stages.lambda, Tr = this.stages.train;
    switch (`${S.stage}.${S.phase}`) {
      // ---------------- Exploration
      case "explore.start": {
        const b = await this.take(); if (this.isEnd(b)) return;
        this.absorb(b); S.t = b.t; Ex.open(S.t); return this.go("open");
      }
      case "explore.open": Ex.query(S.t); return this.go("query");
      case "explore.query": Ex.random(S.t); return this.go("random");
      case "explore.random": Ex.action(S.t); return this.go("action");
      case "explore.action": Ex.result(S.t); return this.go("result");
      case "explore.result": {
        this.net.reset();
        if (S.t < T - 1) {
          const b = await this.take(); if (this.isEnd(b)) return;
          this.absorb(b); Ex.collapse(S.t, false); S.t = b.t; Ex.open(S.t); return this.go("open");
        }
        Ex.collapse(S.t, true); return this.go("done");
      }
      case "explore.done":
        this.switchStage("lambda"); La.init(); S.t = T; return this.go("start");

      // ---------------- Lambda-return
      case "lambda.start":
      case "lambda.closed": {
        if (S.phase === "closed" && S.t === 0) {
          const b = await this.take(); if (this.isEnd(b)) return;
          this.absorb(b);
          this.switchStage("train"); this.net.setMode("train"); this.net.reset();
          S.epoch = b.epoch; S.mb = -1; Tr.init(b); return this.go("ready");
        }
        const b = await this.take(); if (this.isEnd(b)) return;
        this.absorb(b); S.t = b.t; La.open(S.t); return this.go("open");
      }
      case "lambda.open": La.query(S.t); return this.go("query");
      case "lambda.query":
        if (this.D.lam[S.t].is_last) { this.net.reset(); La.close(S.t); return this.go("closed"); }
        La.rnext(S.t); return this.go("rnext");
      case "lambda.rnext": this.net.reset(); La.close(S.t); return this.go("closed");

      // ---------------- Training
      case "train.ready": Tr.showBatches(this.D.epoch); S.mb = -1; return this.go("batches");
      case "train.batches":
      case "train.update": {
        const b = await this.peek();
        if (b.type === "iteration") {
          await this.take(); this.absorb(b); S.mb = b.minibatch; Tr.forward(b); Tr.setTitle(); return this.go("forward");
        }
        // Step 7: the epoch is finished -> remove the minibatches
        this.net.reset(); this.overlay.clear(); Tr.clearBatches(); S.mb = -1;
        if (b.type === "epoch") { await this.take(); this.absorb(b); S.epoch = b.epoch; Tr.newEpoch(); return this.go("ready"); }
        Tr.setTitle();
        return this.go("done");
      }
      case "train.forward": Tr.select(this.D.it); return this.go("select");
      case "train.select": Tr.loss(this.D.it); return this.go("loss");
      case "train.loss": Tr.update(this.D.it, this.S.updates); return this.go("update");
      case "train.done": {
        // Step 8: next exploration phase
        const b = await this.peek(); if (this.isEnd(b)) return;
        this.net.setMode("basic"); this.net.reset();
        S.episode += 1; S.t = 0; S.epoch = 0; S.mb = -1;
        this.D = this.newData();
        this.switchStage("explore"); Ex.reset();
        return this.go("start");
      }
      default:
        console.warn("Unknown state", S.stage, S.phase);
    }
  }

  isStageSwitchNext() {
    const S = this.S;
    return (S.stage === "explore" && S.phase === "done") || (S.stage === "lambda" && S.phase === "closed" && S.t === 0)
      || (S.stage === "train" && S.phase === "done");
  }

  async next() {
    if (this.busy || this.S.ended) return;
    this.busy = true; this.updateButtons();
    try { await this.step(); } catch (e) { console.error(e); toast(e.message || String(e), "error", 8000); }
    this.busy = false;
    this.updateUI();
  }

  /** Remaining number of Next clicks until the end of the current stage / episode (rough estimate). */
  estimate(kind) {
    const S = this.S, T = this.meta.timesteps, M = this.meta.num_minibatches, E = this.meta.num_epochs;
    const order = ["open", "query", "random", "action", "result"];
    const exploreRem = S.phase === "start" ? 5 * T + 1 : S.phase === "done" ? 1 : (T - 1 - S.t) * 5 + (5 - order.indexOf(S.phase)) + 1;
    const lambdaRem = S.phase === "start" ? 4 * T : (S.t + 1) * 4;
    const trainRem = Math.max(2, (E - S.epoch) * (2 + 4 * M) - Math.max(0, S.mb) * 4) + 1;
    const lambdaFull = 4 * T + 1, trainFull = E * (2 + 4 * M) + 2;
    const cur = S.stage === "explore" ? exploreRem : S.stage === "lambda" ? lambdaRem : trainRem;
    if (kind === "stage") return cur;
    if (S.stage === "explore") return cur + lambdaFull + trainFull;
    if (S.stage === "lambda") return cur + trainFull;
    return cur;
  }

  async skip(kind) {
    if (this.busy || this.S.ended) return;
    const S = this.S, st0 = S.stage, ep0 = S.episode;
    const done = kind === "stage"
      ? () => S.stage !== st0
      : () => S.stage === "explore" && S.phase === "start" && S.episode > ep0;
    const tl = this.cfg.timelapse;
    const budget = kind === "stage" ? tl.skip_stage_ms : tl.skip_episode_ms;
    const delay = clamp(budget / Math.max(1, this.estimate(kind)), tl.min_step_ms, tl.max_step_ms);
    this.busy = true; this.timelapse = kind; this.fast = delay < 110;
    Clock.setSpeed(clamp((delay * 1.15) / this.cfg.animation_ms, 0.04, 1));
    this.updateButtons();
    document.body.classList.add("timelapse");
    try {
      while (!done() && !S.ended) {
        const switching = kind === "stage" ? this.isStageSwitchNext() : (S.stage === "train" && S.phase === "done");
        if (switching) { Clock.setSpeed(1); this.fast = false; }   // show the final stage switch at normal speed
        await this.step();
        this.updateUI(true);
        if (!done()) await sleep(delay);
      }
    } catch (e) { console.error(e); toast(e.message || String(e), "error", 8000); }
    Clock.setSpeed(1); this.fast = false;
    document.body.classList.remove("timelapse");
    this.busy = false; this.timelapse = null;
    this.updateUI();
  }

  bindControls() {
    $("#btn-next").addEventListener("click", () => this.next());
    $("#btn-skip-stage").addEventListener("click", () => this.skip("stage"));
    $("#btn-skip-episode").addEventListener("click", () => this.skip("episode"));
    document.addEventListener("keydown", (e) => {
      if (e.target.closest("input, textarea")) return;
      if (e.key === "ArrowRight" || e.key === " " || e.key === "Enter") { e.preventDefault(); this.next(); }
    });
  }

  // ------------------------------------------------------------------------------------------------- UI
  updateButtons() {
    const dis = this.busy || this.S.ended;
    $("#btn-next").disabled = dis;
    $("#btn-skip-stage").disabled = dis;
    $("#btn-skip-episode").disabled = dis;
    $("#btn-next .lbl").textContent = this.S.ended ? "Finished" : "Next";
  }

  updateUI(quick = false) {
    const S = this.S, m = this.meta;
    const key = S.ended ? "end" : `${S.stage}.${S.phase}`;
    this.highlightAlgo(key);
    this.updateButtons();
    const stepTxt = S.stage === "train"
      ? `Epoch <b>${S.epoch + 1}/${m.num_epochs}</b>${S.mb >= 0 ? ` · MB <b>${S.mb + 1}/${m.num_minibatches}</b>` : ""}`
      : S.phase === "start" || S.phase === "done" ? `Steps <b>${m.timesteps}</b>` : `Step <b>${S.t + 1}/${m.timesteps}</b>`;
    $("#status").innerHTML = [
      `<span class="chip">Episode <b>${S.episode}</b></span>`,
      `<span class="chip">${STAGE_NAMES[S.stage]} · ${stepTxt}</span>`,
      `<span class="chip">Global step <b>${fmt(S.step)}</b></span>`,
      `<span class="chip">ε <b>${S.eps.toFixed(4)}</b></span>`,
      `<span class="chip">Updates <b>${S.updates}</b></span>`,
      S.ended ? `<span class="chip ended">Algorithm finished</span>` : "",
    ].join("");
    const ex = explanation(this, key);
    const pill = $("#stage-pill");
    pill.textContent = S.ended ? "done" : `Stage ${STAGES.indexOf(S.stage) + 1} · ${STAGE_NAMES[S.stage]}`;
    pill.className = `pill ${S.stage === "lambda" ? "lambda" : S.stage === "train" ? "train" : ""}`;
    $("#explain-title").innerHTML = ex.title;
    const txt = $("#explain-text");
    if (txt._html !== ex.html) {
      txt._html = ex.html;
      if (quick) txt.innerHTML = ex.html;
      else { txt.classList.add("fade"); setTimeout(() => { txt.innerHTML = ex.html; txt.classList.remove("fade"); }, 140); }
    }
  }
}

// --------------------------------------------------------------------------------------------- explanations
function explanation(app, key) {
  const S = app.S, m = app.meta, D = app.D;
  const I = m.num_envs, T = m.timesteps, t = S.t + 1;
  const n = (k) => tex(String(k));
  switch (key) {
    case "explore.start": return { title: "Collect experience", html: `The agent plays ${n(`I = ${I}`)} CartPole environments <b>in parallel</b> for ${n(`T = ${T}`)} steps. In every step the Q-network is queried once for all environments, an ${tex("\\epsilon")}-greedy action is chosen and executed. Click <b>Next</b> (or press →) to observe the first states.` };
    case "explore.open": return { title: `Step ${t}: observe the states`, html: `Every environment ${tex("i")} is in state ${tex(`s_{i,${t}}`)} (cart position, cart velocity, pole angle, pole angular velocity). The box shows what happens with this state during step ${t}. <b>Hover</b> a state to see its values and the rendered image.` };
    case "explore.query": return { title: "Query the Q-network", html: `All ${I} states are stacked into one batch and passed through the Q-network in a <b>single forward pass</b> (without gradients). It outputs one value ${tex("Q(s, a)")} per action. The <b>greedy</b> action is ${tex("\\arg\\max_a Q(s, a)")}.` };
    case "explore.random": return { title: "Draw random actions", html: `In parallel, a uniformly random action is drawn for every environment – the alternative used for exploration.` };
    case "explore.action": {
      const src = D.source[S.t] || []; const nr = src.filter((x) => x === 1).length;
      return { title: `${tex("\\epsilon")}-greedy selection`, html: `With probability ${tex(`\\epsilon = ${(D.eps[S.t] ?? 0).toFixed(4)}`)} the random action is used (exploration), otherwise the greedy one (exploitation). In this step <b>${nr} of ${I}</b> environments explore. ${tex("\\epsilon")} decays linearly from ${m.epsilon_start} to ${m.epsilon_end} over ${(m.epsilon_decay * 100).toFixed(1)}% of the ${fmt(m.total_timesteps)} total steps.` };
    }
    case "explore.result": return { title: "Execute the actions", html: `The actions are executed: each environment returns a reward ${tex(`r_{i,${t}}`)} and its next state ${tex(`s_{i,${t + 1}}.`)} A <span style="color:#d94141">red dot</span> marks the last state of an episode – in the following step the environment resets automatically and ignores the action (dashed blocks).` };
    case "explore.done": return { title: "Exploration finished", html: `${I} × ${T} = <b>${I * T} transitions</b> ${tex("(s, a, r, s')")} have been collected. Next, the regression targets of the Q-network are computed: the ${tex("\\lambda")}-returns.` };
    case "lambda.start": return { title: `${tex("\\lambda")}-returns`, html: `The ${tex("\\lambda")}-return mixes the bootstrapped estimate ${tex("\\max_{a'} Q(s_{t+1}, a')")} with the return of the next step. It is computed <b>backwards</b> from the last step ${tex("T")} to the first one, reusing ${tex("R_{t+1}")} in every step (${tex(`\\lambda = ${m.lambda_return}`)}, ${tex(`\\gamma = ${m.gamma}`)}).` };
    case "lambda.open": return { title: `Return of step ${t}`, html: `${tex(`R_{t} = r_{t} + \\gamma\\,[\\,(1-\\lambda)\\max_{a'}Q(s_{t+1},a') + \\lambda R_{t+1}\\,]`)}. The reward ${tex(`r_{i,${t}}`)} is known; the two terms in the bracket are filled next.` };
    case "lambda.query": {
      const last = D.lam[S.t] && D.lam[S.t].is_last;
      return { title: "Bootstrap with the Q-network", html: last
        ? `For the <b>last step</b> there is no later return, so the bootstrapped value ${tex("\\max_{a'} Q(s_{T+1}, a')")} is used in both places: ${tex("R_T = r_T + \\gamma \\max_{a'} Q(s_{T+1}, a')")}. If the episode terminated, nothing is bootstrapped.`
        : `The Q-network evaluates the next states ${tex(`s_{i,${t + 1}}`)}; their maximum Q-value enters the formula with weight ${tex("(1-\\lambda)")}. During exploration these values were already computed, so the stored ones are reused.` };
    }
    case "lambda.rnext": return { title: `Reuse ${tex("R_{t+1}")}`, html: `The return of the next step, ${tex(`R_{i,${t + 1}}`)}, enters with weight ${tex("\\lambda")}. If the next state is the end of an episode, ${tex("\\lambda")} is set to 0 for this environment (the next return belongs to a new episode).` };
    case "lambda.closed": return { title: `${tex(`R_{${t}}`)} computed`, html: S.t > 0 ? `The return ${tex(`R_{i,${t}}`)} replaces the reward in the chain. Next: one step further back in time.` : `All returns ${tex(`R_{i,1} \\dots R_{i,${T}}`)} are computed. Next: train the Q-network on the samples ${tex("(s, a, R)")}.` };
    case "train.ready": return { title: `Epoch ${S.epoch + 1} of ${m.num_epochs}`, html: `The ${I * T} samples ${tex("(s_{i,t}, a_{i,t}, R_{i,t})")} are flattened into one list, independent of environment and time. Reset steps (ignored actions) are excluded. Every epoch reshuffles the samples into ${m.num_minibatches} minibatches.` };
    case "train.batches": return { title: "Draw the minibatches", html: `The valid samples are shuffled and split into ${m.num_minibatches} minibatches of size ${tex(`b = ${m.minibatch_size}`)}. The blue lines show which sample ends up in which minibatch. <b>Hover</b> a minibatch to see its samples.` };
    case "train.forward": return { title: `Mini Batch ${S.mb + 1}: forward pass`, html: `The states of the minibatch go through the Q-network – this time <b>with gradients</b>. It returns ${tex("Q(s, \\cdot)")} for both actions.` };
    case "train.select": return { title: "Select the taken actions", html: `Only the Q-value of the action that was actually taken is trained: ${tex("Q_a = Q(s, a)")}, gathered with the actions stored in the minibatch.` };
    case "train.loss": return { title: "Mean squared error", html: `The ${tex("\\lambda")}-returns are the regression targets: ${tex("\\mathcal{L} = \\frac{1}{b}\\sum (R - Q(s,a))^2")}. The targets are constants – no target network is needed in PQN thanks to LayerNorm.` };
    case "train.update": return { title: "Update the network", html: `Backpropagation of ${tex("\\mathcal{L}")}, gradient clipping (max norm 10) and one <b>RAdam</b> step update the parameters ${tex("\\phi")} (learning rate linearly annealed). Update #${S.updates}.` };
    case "train.done": return { title: "Training of this episode finished", html: `All ${m.num_epochs} epochs are done. The updated Q-network is used to collect the next batch of experience. Click <b>Next</b> to start the next exploration phase.` };
    case "end": return { title: "Finished", html: `The PQN generator reached <code>total_timesteps</code>. Reload the page to start again.` };
    default: return { title: "", html: "" };
  }
}

const app = new App();
window.pqnApp = app;
app.init();
