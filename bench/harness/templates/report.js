(function () {
  var LIGHT = {ink:'#1a1a19', muted:'#6b6b66', grid:'#e6e4df', line:'#d5d2cb',
               paper:'#ffffff', series:__SERIES__};
  var DARK  = {ink:'#e9e7e2', muted:'#9a978f', grid:'#2c2b28', line:'#3a3835',
               paper:'#1b1b1a', series:__SERIES_DARK__};

  function isDark() {
    var t = document.documentElement.getAttribute('data-theme');
    if (t === 'dark') return true;
    if (t === 'light') return false;
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
  }

  function apply() {
    if (!window.Plotly) return;
    var c = isDark() ? DARK : LIGHT;
    var axis = {gridcolor: c.grid, linecolor: c.line, zerolinecolor: c.line,
                tickfont: {color: c.muted}, title: {font: {color: c.muted}}};
    document.querySelectorAll('.plotly-graph-div').forEach(function (d) {
      Plotly.relayout(d, {
        'font.color': c.ink,
        'legend.font.color': c.ink,
        'xaxis.gridcolor': axis.gridcolor, 'xaxis.linecolor': axis.linecolor,
        'xaxis.zerolinecolor': axis.zerolinecolor,
        'xaxis.tickfont.color': c.muted, 'xaxis.title.font.color': c.muted,
        'yaxis.gridcolor': axis.gridcolor, 'yaxis.linecolor': axis.linecolor,
        'yaxis.zerolinecolor': axis.zerolinecolor,
        'yaxis.tickfont.color': c.muted, 'yaxis.title.font.color': c.muted,
        'hoverlabel.bgcolor': c.paper, 'hoverlabel.bordercolor': c.line,
        'hoverlabel.font.color': c.ink
      });
      // A shape drawn for an engine (the p99 lines) carries the same tag as
      // its name.
      ((d.layout || {}).shapes || []).forEach(function (s, i) {
        if (!c.series[s.name]) return;
        var change = {};
        change['shapes[' + i + '].line.color'] = c.series[s.name];
        Plotly.relayout(d, change);
      });
      // Series colours are per-trace, so they need restyle rather than relayout.
      var data = d.data || [];
      for (var i = 0; i < data.length; i++) {
        // Only traces tagged by `run_meta_tag`. Matching on the trace name
        // also matched the ambient-load chart, whose colours mean clean and
        // contaminated rather than which engine.
        var name = (data[i].meta || {}).series;
        if (!name || !c.series[name]) continue;
        Plotly.restyle(d, {'marker.color': c.series[name], 'line.color': c.series[name]}, [i]);
      }
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', apply);
  } else {
    apply();
  }
  if (window.matchMedia) {
    var mq = window.matchMedia('(prefers-color-scheme: dark)');
    (mq.addEventListener ? mq.addEventListener.bind(mq, 'change') : mq.addListener.bind(mq))(apply);
  }
  new MutationObserver(apply).observe(document.documentElement,
      {attributes: true, attributeFilter: ['data-theme']});
  // A chart drawn inside a closed <details> is laid out at zero width, so it
  // is resized when its section opens. `toggle` does not bubble; capture does.
  document.addEventListener('toggle', function (e) {
    if (!window.Plotly || !e.target.open) return;
    e.target.querySelectorAll('.plotly-graph-div').forEach(function (d) {
      Plotly.Plots.resize(d);
    });
  }, true);
  // A link into the appendix lands inside a closed <details>, which would
  // scroll to nothing visible; open every disclosure around the target.
  function reveal() {
    var el = location.hash && document.getElementById(location.hash.slice(1));
    for (; el; el = el.parentElement) { if (el.tagName === 'DETAILS') el.open = true; }
  }
  window.addEventListener('hashchange', reveal);
  reveal();
})();
