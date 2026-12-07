(() => {
  const chapter = window.modelingLab;
  const root = document.querySelector('#lab-root');
  const embedded = document.body.classList.contains('embedded');
  const params = new URLSearchParams(location.search);
  const source = location.protocol === 'file:'
    ? 'https://datawhalechina.github.io/hello-mlsys/part1-modeling'
    : '../../part1-modeling';

  function sceneFromHash() {
    return location.hash.slice(1).replace(/^scene-/, '');
  }

  const firstScene = chapter.scenes[0].id;
  const sceneFor = (id) => chapter.scenes.find((scene) => scene.id === id);
  let active = sceneFor(embedded ? params.get('scene') : sceneFromHash()) || sceneFor(firstScene);
  let timer;
  let values;
  let step = 0;

  function mount() {
    stop();
    step = 0;
    values = Object.fromEntries(active.controls.map(({ id, initial }) => [id, initial]));
    const navigation = chapter.scenes.map(({ id, tab }) =>
      '<a href="#scene-' + id + '"' + (id === active.id ? ' aria-current="true"' : '') + '>' + tab + '</a>'
    ).join('');
    const inputs = active.controls.map(({ id, label, options, min, max, increment }) => {
      const element = options
        ? '<select id="' + id + '">' + options.map(([value, text]) => '<option value="' + value + '">' + text + '</option>').join('') + '</select>'
        : '<input type="range" id="' + id + '" min="' + min + '" max="' + max + '" step="' + increment + '">';
      const output = options ? '' : '<output for="' + id + '"></output>';
      return '<div class="control"><label for="' + id + '">' + label + '</label>' + output + element + '</div>';
    }).join('');
    const heading = embedded ? 'h1' : 'h2';
    root.innerHTML = (embedded ? '' :
      '<header class="chap-head"><strong>HELLO MLSYS</strong>' +
      '<a href="' + source + '/chapter' + chapter.number + '/">阅读第 ' + chapter.number + ' 章 →</a></header>' +
      '<div class="chapter-title"><span>第 ' + chapter.number + ' 章</span><h1>' + chapter.title + '</h1></div>' +
      '<nav class="scene-nav" aria-label="互动演示">' + navigation + '</nav>') +
      '<section class="lab" aria-labelledby="lab-title"><div class="lab-head"><div>' +
      '<div class="basis">' + active.basis + '</div><' + heading + ' id="lab-title">' + active.title + '</' + heading + '>' +
      '<p>' + active.prompt + '</p></div>' +
      (embedded ? '<a class="open" href="index.html#scene-' + active.id + '" target="_blank" rel="noopener">独立打开 ↗</a>' : '') +
      '</div><div class="lab-body"><div class="controls">' + inputs + '</div>' +
      '<div class="viz"><div id="chart"></div><dl id="metrics"></dl><p id="insight"></p></div></div>' +
      '<div class="playback"><button type="button" id="play">播放</button>' +
      '<button type="button" id="next">下一步</button><button type="button" id="reset">重置</button>' +
      '<input id="timeline" aria-label="演示进度" type="range" min="0" max="' + (active.steps.length - 1) + '" step="1">' +
      '<output id="step-count" for="timeline"></output></div>' +
      '<p class="source">' + active.source + '</p></section>';

    for (const control of active.controls) {
      root.querySelector('#' + control.id).addEventListener('input', (event) => {
        stop();
        values[control.id] = Number(event.target.value);
        const position = active.steps.indexOf(values[active.playKey]);
        if (position >= 0) step = position;
        render();
      });
    }
    root.querySelector('#play').addEventListener('click', () => {
      if (timer !== undefined) {
        stop();
        return;
      }
      if (step === active.steps.length - 1) seek(0);
      timer = setInterval(() => {
        seek(step + 1);
        if (step === active.steps.length - 1) stop();
      }, 820);
      root.querySelector('#play').textContent = '暂停';
    });
    root.querySelector('#next').addEventListener('click', () => {
      stop();
      seek((step + 1) % active.steps.length);
    });
    root.querySelector('#reset').addEventListener('click', () => {
      stop();
      for (const { id, initial } of active.controls) values[id] = initial;
      step = active.steps.indexOf(values[active.playKey]);
      render();
    });
    root.querySelector('#timeline').addEventListener('input', (event) => {
      stop();
      seek(Number(event.target.value));
    });
    step = active.steps.indexOf(values[active.playKey]);
    render();
  }

  function stop() {
    clearInterval(timer);
    timer = undefined;
    const play = root.querySelector('#play');
    if (play) play.textContent = '播放';
  }

  function seek(position) {
    step = position;
    values[active.playKey] = active.steps[step];
    render();
  }

  function render() {
    for (const { id, options, format } of active.controls) {
      root.querySelector('#' + id).value = values[id];
      if (!options) root.querySelector('output[for="' + id + '"]').value = format ? format(values[id]) : values[id];
    }
    const result = active.render(values);
    root.querySelector('#chart').innerHTML = result.chart;
    root.querySelector('#metrics').innerHTML = result.metrics.map(([label, value]) =>
      '<div><dt>' + label + '</dt><dd>' + value + '</dd></div>'
    ).join('');
    root.querySelector('#insight').textContent = result.insight;
    root.querySelector('#timeline').value = step;
    root.querySelector('#step-count').value = (step + 1) + ' / ' + active.steps.length;
  }

  mount();
  if (!embedded) {
    window.addEventListener('hashchange', () => {
      const scene = sceneFor(sceneFromHash()) || sceneFor(firstScene);
      if (active.id === scene.id) return;
      active = scene;
      mount();
    });
  }
  if (embedded && window.parent !== window && location.origin !== 'null') {
    const observer = new ResizeObserver(() => {
      window.parent.postMessage({
        type: 'hello-mlsys:formula-height',
        scene: params.get('scene') || firstScene,
        height: Math.ceil(root.getBoundingClientRect().height) + 2,
      }, location.origin);
    });
    observer.observe(root);
  }
})();

function barRows(rows, max) {
  return '<div class="bar-rows">' + rows.map(([label, value, text, color]) =>
    '<div class="bar-row"><span>' + label + '</span><div class="bar-track" aria-hidden="true">' +
    '<div class="bar-fill ' + color + '" style="width:' + Math.min(100, value / max * 100) + '%"></div></div>' +
    '<strong>' + text + '</strong></div>'
  ).join('') + '</div>';
}

function stackedBar(parts, max) {
  return '<div class="stack" aria-hidden="true">' + parts.map(([, value, , color]) =>
    '<div class="' + color + '" style="width:' + Math.min(100, value / max * 100) + '%"></div>'
  ).join('') + '</div><ul class="legend">' + parts.map(([label, , text, color]) =>
    '<li><i class="' + color + '"></i>' + label + ' <strong>' + text + '</strong></li>'
  ).join('') + '</ul>';
}
