// tab switching
function switchTab(tab, el) {
    document.querySelectorAll('.tab-content').forEach(t => t.classList.add('hidden'));
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.getElementById('tab-' + tab).classList.remove('hidden');
    el.classList.add('active');
}

// load dataset info
fetch('/api/dataset').then(r => r.json()).then(data => {
    const info = document.getElementById('datasetInfo');
    info.innerHTML = `
        <div class="data-preview">
            <p><strong>${data.samples}</strong> training samples · Avg response: <strong>${data.avg_response_length}</strong> chars</p>
            <p style="margin:8px 0;color:#555">Preview:</p>
            ${data.preview.map(p => `<div class="data-row"><span class="data-label">Q:</span> ${p.instruction}<br><span style="color:#666">A: ${p.response.substring(0, 100)}...</span></div>`).join('')}
        </div>
    `;
});

// training
async function startTraining() {
    const btn = document.getElementById('trainBtn');
    btn.disabled = true; btn.textContent = '⏳ Training...';

    try {
        const res = await fetch('/api/train', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                epochs: +document.getElementById('epochs').value,
                learning_rate: +document.getElementById('lr').value,
                lora_rank: +document.getElementById('rank').value,
                lora_alpha: +document.getElementById('alpha').value,
                batch_size: +document.getElementById('batchSize').value
            })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail);
        renderTrainResults(data);
    } catch (err) { alert('Error: ' + err.message); }

    btn.disabled = false; btn.textContent = '▶ Start Training';
}

function renderTrainResults(data) {
    const results = document.getElementById('trainResults');
    results.classList.remove('hidden');

    document.getElementById('trainMetrics').innerHTML = `
        <div class="metric-card"><div class="metric-value">${data.metrics.final_loss}</div><div class="metric-label">Final Loss</div></div>
        <div class="metric-card"><div class="metric-value">${data.metrics.loss_reduction}%</div><div class="metric-label">Loss Reduction</div></div>
        <div class="metric-card"><div class="metric-value">${data.metrics.accuracy_improvement}</div><div class="metric-label">Accuracy Improvement</div></div>
    `;

    // draw loss chart
    drawLossChart(data.loss_history);

    // epoch table
    document.getElementById('epochTable').innerHTML = data.epoch_metrics.map(e => `
        <div class="epoch-row"><span>Epoch ${e.epoch}</span><span>Loss: ${e.train_loss}</span><span>LR: ${e.learning_rate}</span></div>
    `).join('');

    results.scrollIntoView({ behavior: 'smooth' });
}

function drawLossChart(losses) {
    const canvas = document.getElementById('lossCanvas');
    const ctx = canvas.getContext('2d');
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const max = Math.max(...losses) * 1.1;
    const min = Math.min(...losses) * 0.9;
    const pad = 40;

    // grid
    ctx.strokeStyle = '#1e1e2e'; ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
        const y = pad + (h - pad * 2) * (i / 4);
        ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(w - 10, y); ctx.stroke();
        ctx.fillStyle = '#555'; ctx.font = '10px Inter';
        ctx.fillText((max - (max - min) * (i / 4)).toFixed(2), 2, y + 3);
    }

    // loss line
    ctx.beginPath();
    ctx.strokeStyle = '#06b6d4'; ctx.lineWidth = 2;
    losses.forEach((v, i) => {
        const x = pad + (w - pad - 10) * (i / (losses.length - 1));
        const y = pad + (h - pad * 2) * ((max - v) / (max - min));
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.stroke();

    // labels
    ctx.fillStyle = '#666'; ctx.font = '10px Inter';
    ctx.fillText('Steps →', w / 2, h - 5);
    ctx.save(); ctx.rotate(-Math.PI / 2); ctx.fillText('Loss', -h / 2, 10); ctx.restore();
}

// evaluation
async function evaluate() {
    const q = document.getElementById('evalQ').value.trim();
    if (!q) { alert('Enter a question'); return; }

    const results = document.getElementById('evalResults');
    results.classList.add('hidden');
    document.getElementById('baseOutput').innerHTML = 'Loading...';
    document.getElementById('ftOutput').innerHTML = 'Loading...';
    results.classList.remove('hidden');

    try {
        const res = await fetch('/api/evaluate', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question: q })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail);

        document.getElementById('baseOutput').innerHTML = marked.parse(data.base_model.response) + `<p style="color:#555;font-size:0.72rem;margin-top:10px">${data.base_model.word_count} words</p>`;
        document.getElementById('ftOutput').innerHTML = marked.parse(data.fine_tuned.response) + `<p style="color:#555;font-size:0.72rem;margin-top:10px">${data.fine_tuned.word_count} words · ${data.comparison.detail_improvement}</p>`;
    } catch (err) { document.getElementById('baseOutput').innerHTML = `Error: ${err.message}`; }
}

// load history
async function loadHistory() {
    try {
        const res = await fetch('/api/runs');
        const data = await res.json();
        document.getElementById('historyList').innerHTML = data.runs.length === 0
            ? '<p style="color:#555;font-size:0.82rem">No training runs yet</p>'
            : data.runs.map(r => `
                <div class="run-item">
                    <div><div class="run-info">r=${r.config.lora_rank} α=${r.config.lora_alpha} e=${r.config.epochs} · ${r.config.dataset_size} samples</div><div class="run-meta">${r.timestamp}</div></div>
                    <div class="run-loss">${r.metrics.final_loss}</div>
                </div>
            `).join('');
    } catch {}
}
loadHistory();
