import React, { useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Area, AreaChart, CartesianGrid, Line, LineChart, ResponsiveContainer,
  Tooltip, XAxis, YAxis
} from "recharts";
import {
  Activity, ArrowDownRight, ArrowUpRight, BarChart3, CalendarDays,
  CircleHelp, Clock3, Gauge, LayoutDashboard, Play, ShieldCheck,
  SlidersHorizontal, TrendingUp, Wallet, X
} from "lucide-react";
import "./style.css";

const API = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
const strategyOptions = [
  ["sma_crossover", "Moving Average Crossover", "Compares a fast and slow average price."],
  ["momentum", "Momentum", "Checks how strongly price has moved recently."],
  ["mean_reversion", "Price Band Strategy", "Looks for unusually large moves away from an average."],
  ["rsi", "RSI", "Studies recent buying and selling strength."]
];

const indianStocks = [
  { ticker: "RELIANCE.NS", name: "Reliance Industries" },
  { ticker: "TCS.NS", name: "Tata Consultancy Services" },
  { ticker: "HDFCBANK.NS", name: "HDFC Bank" },
  { ticker: "ICICIBANK.NS", name: "ICICI Bank" },
  { ticker: "INFY.NS", name: "Infosys" },
  { ticker: "SBIN.NS", name: "State Bank of India" },
  { ticker: "ITC.NS", name: "ITC" },
  { ticker: "LT.NS", name: "Larsen & Toubro" },
  { ticker: "AXISBANK.NS", name: "Axis Bank" },
  { ticker: "KOTAKBANK.NS", name: "Kotak Mahindra Bank" },
  { ticker: "BHARTIARTL.NS", name: "Bharti Airtel" },
  { ticker: "MARUTI.NS", name: "Maruti Suzuki" },
  { ticker: "M&M.NS", name: "Mahindra & Mahindra" },
  { ticker: "SUNPHARMA.NS", name: "Sun Pharma" },
  { ticker: "TITAN.NS", name: "Titan Company" },
  { ticker: "ASIANPAINT.NS", name: "Asian Paints" },
  { ticker: "NTPC.NS", name: "NTPC" },
  { ticker: "POWERGRID.NS", name: "Power Grid" },
  { ticker: "ONGC.NS", name: "ONGC" },
  { ticker: "WIPRO.NS", name: "Wipro" }
];
const money = (n) => new Intl.NumberFormat("en-IN", { style: "currency", currency: "INR", maximumFractionDigits: 0 }).format(n);
const pct = (n) => `${n >= 0 ? "+" : ""}${(n * 100).toFixed(2)}%`;
const num = (n) => Number(n).toFixed(2);


function PortfolioWorkspace() {
  const [tickers, setTickers] = useState(["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"]);
  const [stockToAdd, setStockToAdd] = useState("ICICIBANK.NS");
  const [strategy, setStrategy] = useState("sma_crossover");
  const [weightMethod, setWeightMethod] = useState("equal");
  const [start, setStart] = useState("2019-01-01");
  const [end, setEnd] = useState("2025-12-31");
  const [capital, setCapital] = useState("100000");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const portfolioChart = useMemo(() => {
    if (!result) return [];
    return result.chart.dates.map((date, i) => ({
      date,
      portfolio: result.chart.portfolio[i],
      benchmark: result.chart.benchmark[i]
    }));
  }, [result]);

  function addStock() {
    if (!stockToAdd || tickers.includes(stockToAdd) || tickers.length >= 10) return;
    setTickers(current => [...current, stockToAdd]);
    setResult(null);
  }

  function removeStock(ticker) {
    setTickers(current => current.filter(item => item !== ticker));
    setResult(null);
  }

  async function runPortfolio(e) {
    e.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(`${API}/api/portfolio-backtest`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tickers,
          strategy,
          weight_method: weightMethod,
          start_date: start,
          end_date: end,
          initial_capital: Number(capital),
          commission_pct: 0.001
        })
      });

      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "The portfolio test could not be completed.");
      setResult(body);
    } catch (err) {
      setError(err.message || "Could not connect to the portfolio backtesting engine.");
    } finally {
      setLoading(false);
    }
  }

  const metrics = result?.metrics;
  const allocationEntries = result
    ? Object.entries(result.average_allocation).sort((a, b) => b[1] - a[1])
    : [];
  const averageInvestedWeight = allocationEntries.reduce((sum, [, weight]) => sum + weight, 0);
  const averageCashWeight = Math.max(0, 1 - averageInvestedWeight);

  return (
    <div className="portfolio-workspace">
      <div className="portfolio-intro">
        <div>
          <span className="eyebrow">MULTI-ASSET ANALYSIS</span>
          <h2>Build a stock portfolio.</h2>
          <p>Test how a group of Indian stocks would have performed together in the past.</p>
        </div>
        <span className="portfolio-count">{tickers.length} / 10 stocks selected</span>
      </div>

      <div className="portfolio-layout">
        <div className="panel portfolio-config">
          <div className="panel-heading">
            <div className="heading-icon"><Wallet size={19}/></div>
            <div><h2>Your portfolio</h2><p>Add at least two Indian stocks.</p></div>
          </div>

          <form onSubmit={runPortfolio}>
            <label>Add a company</label>
            <div className="add-stock-row">
              <select value={stockToAdd} onChange={e => setStockToAdd(e.target.value)}>
                {indianStocks.map(stock => (
                  <option key={stock.ticker} value={stock.ticker} disabled={tickers.includes(stock.ticker)}>
                    {stock.name} ({stock.ticker})
                  </option>
                ))}
              </select>
              <button type="button" className="add-stock-button" onClick={addStock} disabled={tickers.length >= 10 || tickers.includes(stockToAdd)}>
                Add
              </button>
            </div>

            <div className="selected-stocks">
              {tickers.map(ticker => {
                const stock = indianStocks.find(item => item.ticker === ticker);
                return (
                  <div className="selected-stock" key={ticker}>
                    <div><b>{stock?.name || ticker}</b><span>{ticker}</span></div>
                    <button type="button" onClick={() => removeStock(ticker)} aria-label={`Remove ${ticker}`} disabled={tickers.length <= 2}>×</button>
                  </div>
                );
              })}
            </div>
            <div className="hint">Keep between 2 and 10 stocks. At least two are required.</div>

            <label>Strategy</label>
            <select value={strategy} onChange={e => setStrategy(e.target.value)}>
              {strategyOptions.map(([id, name]) => <option key={id} value={id}>{name}</option>)}
            </select>

            <label>How should money be allocated?</label>
            <select value={weightMethod} onChange={e => setWeightMethod(e.target.value)}>
              <option value="equal">Equal weight — split evenly</option>
              <option value="volatility_parity">Inverse volatility — favour lower-volatility stocks</option>
              <option value="momentum">Momentum — favour stronger recent performers</option>
            </select>
            <div className="hint">
              Equal weight splits money evenly across active stocks. Inverse volatility gives relatively more weight to stocks with lower recent volatility. Momentum favours stocks with stronger recent returns. Any unallocated amount remains in cash.
            </div>

            <div className="two-fields">
              <div><label>From</label><input type="date" value={start} onChange={e => setStart(e.target.value)} required/></div>
              <div><label>To</label><input type="date" value={end} onChange={e => setEnd(e.target.value)} required/></div>
            </div>

            <label>Starting amount</label>
            <div className="capital-input"><span>₹</span><input type="number" min="1" value={capital} onChange={e => setCapital(e.target.value)} required/></div>
            <button className="run-button" type="submit" disabled={loading || tickers.length < 2}>
              <Play size={17} fill="currentColor"/>
              {loading ? "Testing portfolio..." : "Run portfolio test"}
            </button>
          </form>

          {error && <div className="error-box"><b>Portfolio test failed</b><span>{error}</span></div>}
        </div>

        <div className="portfolio-results">
          {!result ? (
            <div className="panel portfolio-empty">
              <div className="empty-illustration"><BarChart3 size={36}/></div>
              <span className="eyebrow">PORTFOLIO RESULTS</span>
              <h2>Your combined performance will appear here.</h2>
              <p>Select your stocks, choose an allocation method, and run the historical simulation.</p>
            </div>
          ) : (
            <>
              <div className="result-heading">
                <div><span className="eyebrow">PORTFOLIO TEST COMPLETE</span><h2>{result.tickers.length} Indian stocks <span className="muted">·</span> {result.strategy}</h2><p>{result.start_date} to {result.end_date}</p></div>
                <span className="complete-pill"><i/> Historical test</span>
              </div>

              <div className="metric-grid portfolio-metrics">
                <div className="metric-card"><div className="metric-top">Ending value</div><strong>{money(metrics.final_value)}</strong><small>Started with {money(metrics.initial_capital)}</small></div>
                <div className="metric-card"><div className="metric-top">Overall change</div><strong className={metrics.total_return >= 0 ? "positive" : "negative"}>{pct(metrics.total_return)}</strong><small>Across the selected period</small></div>
                <div className="metric-card"><div className="metric-top">Largest fall</div><strong className="negative">{pct(metrics.max_drawdown)}</strong><small>From a previous portfolio high</small></div>
                <div className="metric-card"><div className="metric-top">Sharpe ratio</div><strong>{num(metrics.sharpe_ratio)}</strong><small>Return relative to volatility</small></div>
              </div>

              <div className="panel chart-panel">
                <div className="chart-title"><div><h3>Portfolio value over time</h3><p>Combined portfolio compared with the equal-weight buy-and-hold benchmark.</p></div></div>
                <div className="legend"><span><i className="legend-green"/> Portfolio strategy</span><span><i className="legend-gray"/> Buy and hold</span></div>
                <ResponsiveContainer width="100%" height={285}>
                  <LineChart data={portfolioChart} margin={{top:10,right:8,left:4,bottom:0}}>
                    <CartesianGrid stroke="#edf0f2" vertical={false}/>
                    <XAxis dataKey="date" tickFormatter={v => v.slice(0,4)} minTickGap={40} tickLine={false} axisLine={false}/>
                    <YAxis tickFormatter={v => `₹${Math.round(v/1000)}k`} tickLine={false} axisLine={false} width={58}/>
                    <Tooltip formatter={v => money(v)} labelFormatter={v => `Date: ${v}`}/>
                    <Line type="monotone" dataKey="portfolio" name="Portfolio strategy" stroke="#14966b" strokeWidth={2.5} dot={false} connectNulls />
                    <Line type="monotone" dataKey="benchmark" name="Buy and hold" stroke="#64748b" strokeWidth={2.5} dot={false} connectNulls />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              <div className="panel allocation-panel">
                <h3>Average portfolio allocation</h3>
                <p>Average share of the portfolio assigned to each stock during the test.</p>
                {allocationEntries.map(([ticker, weight]) => {
                  const stock = indianStocks.find(item => item.ticker === ticker);
                  return (
                    <div className="allocation-row" key={ticker}>
                      <div className="allocation-label"><b>{stock?.name || ticker}</b><strong>{(weight * 100).toFixed(1)}%</strong></div>
                      <div className="allocation-track"><span style={{width: `${Math.max(0, Math.min(100, weight * 100))}%`}}/></div>
                    </div>
                  );
                })}
                <div className="allocation-row cash-allocation-row">
                  <div className="allocation-label"><b>Cash / Uninvested</b><strong>{(averageCashWeight * 100).toFixed(1)}%</strong></div>
                  <div className="allocation-track"><span style={{width: `${Math.max(0, Math.min(100, averageCashWeight * 100))}%`}}/></div>
                </div>
              </div>

              <div className="notice"><ShieldCheck size={17}/><span>{result.notice} This simulation does not include every real-world cost, tax or execution constraint.</span></div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}


function App() {
  const [ticker, setTicker] = useState("RELIANCE.NS");
  const [strategy, setStrategy] = useState("sma_crossover");
  const [start, setStart] = useState("2019-01-01");
  const [end, setEnd] = useState("2025-12-31");
  const [capital, setCapital] = useState("100000");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [activeTab, setActiveTab] = useState("overview");
  const [help, setHelp] = useState("");

  const chosen = strategyOptions.find(x => x[0] === strategy);
  const selectedStock = indianStocks.find(
    stock => stock.ticker === ticker.trim().toUpperCase()
  );
  const chartData = useMemo(() => {
    if (!result) return [];
    return result.chart.dates.map((date, i) => ({
      date, strategy: result.chart.strategy[i],
      buyHold: result.chart.buy_and_hold[i],
      drawdown: result.chart.drawdown[i]
    }));
  }, [result]);

  async function runBacktest(e) {
    e.preventDefault();
    setLoading(true); setError(""); setResult(null);
    try {
      const response = await fetch(`${API}/api/backtest`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ticker: ticker.trim(), strategy,
          start_date: start, end_date: end,
          initial_capital: Number(capital), commission_pct: 0.001
        })
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "The backtest could not be completed.");
      setResult(body);
      setActiveTab("overview");
    } catch (err) {
      setError(err.message || "Could not connect to the backtest engine. Make sure the Python server is running.");
    } finally {
      setLoading(false);
    }
  }

  const m = result?.metrics;
  const cards = m ? [
    { label: "Ending value", value: money(m.final_value), sub: `Started with ${money(m.initial_capital)}`, icon: Wallet, tone: m.final_value >= m.initial_capital ? "green" : "red", help: "The estimated value of the account at the end of the selected historical period." },
    { label: "Overall change", value: pct(m.total_return), sub: "Across the selected period", icon: TrendingUp, tone: m.total_return >= 0 ? "green" : "red", help: "How much the starting amount grew or fell over the entire test." },
    { label: "Largest fall", value: pct(m.max_drawdown), sub: "From a previous high point", icon: ArrowDownRight, tone: "amber", help: "The biggest fall from a previous account high to a later low. It helps show how uncomfortable the ride could have been." },
    { label: "Profitable trades", value: pct(m.win_rate), sub: `${m.num_trades} trades counted`, icon: Gauge, tone: "blue", help: "The share of completed trades that made money. A high win rate alone does not guarantee a good result." }
  ] : [];

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark"><Activity size={21}/></div><div><b>Backtest Studio</b><small>Learn from market history</small></div></div>
      <div className="side-label">WORKSPACE</div>
      <button className={`nav-item ${activeTab === "overview" ? "active" : ""}`} onClick={() => setActiveTab("overview")}><LayoutDashboard size={18}/> Overview</button>
      <button className={`nav-item ${activeTab === "results" ? "active" : ""}`} onClick={() => setActiveTab("results")}><BarChart3 size={18}/> Results</button>
      <button className={`nav-item ${activeTab === "portfolio" ? "active" : ""}`} onClick={() => setActiveTab("portfolio")}><Wallet size={18}/> Portfolio Builder</button>
      <div className="sidebar-note"><ShieldCheck size={18}/><div><b>Historical analysis</b><span>This tool studies what a strategy would have done in the past. It does not predict future prices.</span></div></div>
      <div className="sidebar-bottom"><span className="status-dot"/> Backtesting engine interface</div>
    </aside>

    <main className="main">
      <header className="topbar"><div><span className="eyebrow">QUANTITATIVE ANALYSIS</span><h1>Understand how a strategy performed.</h1><p>Test an idea on historical stock prices—without placing a real trade.</p></div><div className="top-chip"><Activity size={16}/> Research workspace</div></header>

      {activeTab === "portfolio" ? <PortfolioWorkspace /> : <>
      <section className="workspace-grid">
        <div className="panel config-panel">
          <div className="panel-heading"><div className="heading-icon"><SlidersHorizontal size={19}/></div><div><h2>Set up your test</h2><p>Choose what you want to study.</p></div></div>
          <form onSubmit={runBacktest}>
            <label>Choose an Indian company <button type="button" className="help" onClick={() => setHelp("Choose a suggested NSE-listed company or enter its Yahoo Finance ticker. Indian NSE tickers usually end in .NS, for example RELIANCE.NS or M&M.NS. Data availability depends on Yahoo Finance.")}><CircleHelp size={14}/></button></label>
            <input
              list="indian-stock-list"
              value={ticker}
              onChange={e => setTicker(e.target.value.toUpperCase())}
              placeholder="Search company or enter ticker..."
              required
            />
            <datalist id="indian-stock-list">
              {indianStocks.map(stock => (
                <option key={stock.ticker} value={stock.ticker} label={stock.name} />
              ))}
            </datalist>
            <div className="hint">
              {selectedStock
                ? `Selected: ${selectedStock.name}`
                : "Choose a suggested company or enter a Yahoo Finance ticker."}
            </div>

            <label>Strategy <button type="button" className="help" onClick={() => setHelp("A strategy is a set of simple rules that decides when the simulation holds a stock or stays in cash. This project uses long-only rules and compares their historical results. It does not open short positions.")}><CircleHelp size={14}/></button></label>
            <select value={strategy} onChange={e => setStrategy(e.target.value)}>
              {strategyOptions.map(([id, name]) => <option key={id} value={id}>{name}</option>)}
            </select>
            <div className="strategy-description">{chosen[2]}</div>

            <div className="two-fields">
              <div><label>From</label><input type="date" value={start} onChange={e => setStart(e.target.value)} required/></div>
              <div><label>To</label><input type="date" value={end} onChange={e => setEnd(e.target.value)} required/></div>
            </div>
            <label>Starting amount</label>
            <div className="capital-input"><span>₹</span><input type="number" min="1" value={capital} onChange={e => setCapital(e.target.value)} required/></div>
            <div className="hint">The simulation starts with this amount. It does not use real money.</div>
            <button className="run-button" type="submit" disabled={loading}><Play size={17} fill="currentColor"/>{loading ? "Running historical test..." : "Run backtest"}</button>
          </form>
          {error && <div className="error-box"><b>We couldn't run this test</b><span>{error}</span></div>}
          {help && <div className="help-pop"><button onClick={() => setHelp("")} aria-label="Close"><X size={15}/></button>{help}</div>}
        </div>

        <div className="right-column">
          {!result ? <div className="empty-state panel">
            <div className="empty-illustration"><div className="empty-bars"><i/><i/><i/><i/><i/></div><TrendingUp size={38}/></div>
            <span className="eyebrow">YOUR ANALYSIS WILL APPEAR HERE</span>
            <h2>Start with a simple question.</h2>
            <p>“If I had followed this set of rules in the past, how would my money have changed?”</p>
            <div className="steps"><div><span>01</span>Choose a stock</div><div><span>02</span>Pick a strategy</div><div><span>03</span>Explore the results</div></div>
          </div> : <>
            <div className="result-heading"><div><span className="eyebrow">BACKTEST COMPLETE</span><h2>{result.ticker} <span className="muted">·</span> {result.strategy}</h2><p>{result.start_date} to {result.end_date}</p></div><span className="complete-pill"><i/> Historical test</span></div>
            <div className="metric-grid">
              {cards.map(({label,value,sub,icon:Icon,tone,help:helpText}) => <div className="metric-card" key={label}>
                <div className="metric-top"><span>{label}</span><button className="help" onClick={() => setHelp(helpText)}><CircleHelp size={14}/></button><div className={`metric-icon ${tone}`}><Icon size={17}/></div></div>
                <strong className={tone === "red" ? "negative" : tone === "green" ? "positive" : ""}>{value}</strong><small>{sub}</small>
              </div>)}
            </div>
            <div className="tabbar"><button className={activeTab === "overview" ? "selected" : ""} onClick={() => setActiveTab("overview")}>Money over time</button><button className={activeTab === "results" ? "selected" : ""} onClick={() => setActiveTab("results")}>More details</button></div>
            {activeTab === "overview" ? <div className="panel chart-panel">
              <div className="chart-title"><div><h3>How the account value changed</h3><p>Strategy compared with simply buying and holding.</p></div><span className="chart-period"><CalendarDays size={14}/>{result.start_date.slice(0,4)}–{result.end_date.slice(0,4)}</span></div>
              <div className="legend"><span><i className="legend-green"/> Strategy rules</span><span><i className="legend-gray"/> Buy and hold</span></div>
              <ResponsiveContainer width="100%" height={285}>
                <AreaChart data={chartData} margin={{top:10,right:8,left:4,bottom:0}}>
                  <defs><linearGradient id="strategyFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#14966b" stopOpacity={0.18}/><stop offset="100%" stopColor="#14966b" stopOpacity={0}/></linearGradient></defs>
                  <CartesianGrid stroke="#edf0f2" vertical={false}/>
                  <XAxis dataKey="date" tickFormatter={v => v.slice(0,4)} minTickGap={40} tickLine={false} axisLine={false}/>
                  <YAxis tickFormatter={v => `₹${Math.round(v/1000)}k`} tickLine={false} axisLine={false} width={58}/>
                  <Tooltip formatter={(v) => money(v)} labelFormatter={v => `Date: ${v}`}/>
                  <Area type="monotone" dataKey="strategy" name="Strategy rules" stroke="#14966b" strokeWidth={2.5} fill="url(#strategyFill)" dot={false}/>
                  <Line type="monotone" dataKey="buyHold" name="Buy and hold" stroke="#9aa4af" strokeWidth={1.8} dot={false}/>
                </AreaChart>
              </ResponsiveContainer>
              <div className="chart-foot"><span><Clock3 size={14}/> Daily historical values</span><span>Values shown in ₹</span></div>
            </div> : <div className="panel details-panel">
              <h3>What these numbers mean</h3>
              <div className="detail-row"><div><b>Average yearly growth</b><span>Estimated annual growth rate over the test period.</span></div><strong>{pct(m.cagr)}</strong></div>
              <div className="detail-row"><div><b>Return compared with risk</b><span>A score that considers how uneven the returns were. Higher is generally better, but it is not a guarantee.</span></div><strong>{num(m.sharpe_ratio)}</strong></div>
              <div className="detail-row"><div><b>Buy-and-hold change</b><span>What the same starting amount would have done if it was simply held.</span></div><strong>{pct(m.benchmark_return)}</strong></div>
              <div className="detail-row"><div><b>Number of trades</b><span>Number of completed entry-to-exit trades. A position still open at the end of the test is not counted.</span></div><strong>{m.num_trades}</strong></div>
              <div className="detail-row"><div><b>Largest fall</b><span>Biggest drop from an earlier account high.</span></div><strong>{pct(m.max_drawdown)}</strong></div>
            </div>}
            <div className="notice"><ShieldCheck size={17}/><span>{result.notice} Real-world results can differ because of taxes, liquidity, slippage and other costs not fully represented here.</span></div>
          </>}
        </div>
      </section>
      </>}
      <footer>Backtest Studio <span>·</span> Educational historical analysis only. Not financial advice.</footer>
    </main>
  </div>;
}

createRoot(document.getElementById("root")).render(<App/>);
