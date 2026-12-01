const $ = id => document.getElementById(id);
let stateData = null;
let charts = {};

function finite(value) { return value !== null && value !== undefined && Number.isFinite(Number(value)); }
function percent(value) { return finite(value) ? (Number(value) * 100).toFixed(2) + "%" : "Not available"; }
function number(value, digits=3) { return finite(value) ? Number(value).toFixed(digits) : "Not available"; }
function time(value) { return value ? new Date(value).toLocaleString() : "Not available"; }
function escapeHtml(value) { return String(value).replace(/[&<>"']/g, c => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#039;" }[c])); }
async function api(path, options={}) {
    const response = await fetch(path, { ...options, headers: { "Content-Type":"application/json", ...(options.headers || {}) } });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.error || `Request failed: ${response.status}`);
    return body;
}

function card(label, value, note="", danger=false) {
    return `<div class="metric-card ${danger?"danger":""}"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong><small>${escapeHtml(note)}</small></div>`;
}

function makeChart(id, config) {
    if (!$(id)) return null;
    return new Chart($(id), config);
}

function initializeCharts() {
    charts.performance = makeChart("performanceChart", {
        type:"line", data:{labels:[],datasets:[
            {label:"Accuracy",data:[],borderColor:"#35baff",tension:.3},
            {label:"Precision",data:[],borderColor:"#a78bfa",tension:.3},
            {label:"Recall",data:[],borderColor:"#35dda0",tension:.3},
            {label:"F1",data:[],borderColor:"#ffb86b",tension:.3}
        ]}, options:{responsive:true,plugins:{legend:{labels:{color:"#a8bfd5",boxWidth:10}}},scales:{x:{ticks:{color:"#8198b2"},grid:{color:"#20334a"}},y:{min:0,max:1,ticks:{color:"#8198b2",callback:v=>Math.round(v*100)+"%"},grid:{color:"#20334a"}}}}
    });
    charts.decision = makeChart("decisionChart", {
        type:"bar",data:{labels:["Accepted","Rejected"],datasets:[{data:[0,0],backgroundColor:["#35dda0","#ff657b"],borderRadius:5}]},
        options:{responsive:true,plugins:{legend:{display:false}},scales:{x:{ticks:{color:"#a8bfd5"},grid:{display:false}},y:{beginAtZero:true,ticks:{precision:0,color:"#8198b2"},grid:{color:"#20334a"}}}}
    });
    charts.learning = makeChart("learningChart", {
        type:"line",data:{labels:[],datasets:[
            {label:"Accuracy",data:[],borderColor:"#35baff",tension:.3},{label:"Precision",data:[],borderColor:"#a78bfa",tension:.3},{label:"Recall",data:[],borderColor:"#35dda0",tension:.3},{label:"F1",data:[],borderColor:"#ffb86b",tension:.3}
        ]},options:{responsive:true,plugins:{legend:{labels:{color:"#a8bfd5"}}},scales:{x:{ticks:{color:"#8198b2"}},y:{min:0,max:1,ticks:{color:"#8198b2",callback:v=>Math.round(v*100)+"%"}}}}
    });
    charts.energy = makeChart("energyChart", {
        type:"line",data:{labels:[],datasets:[{label:"Simulated energy used",data:[],borderColor:"#42e6e1",backgroundColor:"rgba(66,230,225,.12)",fill:true,tension:.3}]},
        options:{responsive:true,plugins:{legend:{labels:{color:"#a8bfd5"}}},scales:{x:{ticks:{color:"#8198b2"}},y:{beginAtZero:true,ticks:{color:"#8198b2"}}}}
    });
}

function navigate(hash) {
    const pageId = (hash || "#overview").replace("#","");
    document.querySelectorAll(".page").forEach(page => page.classList.toggle("active", page.id === pageId));
    document.querySelectorAll(".nav-link").forEach(link => link.classList.toggle("active", link.dataset.page === pageId));
    const page = $(pageId);
    if (page) { $("pageTitle").textContent = page.dataset.title || "FEDGUARD"; $("breadcrumb").textContent = "WORKSPACE / " + (page.dataset.title || ""); }
    if (pageId === "topology" && stateData) window.renderTopologyState(stateData);
}

document.querySelectorAll(".nav-link").forEach(link => link.addEventListener("click", () => navigate(link.getAttribute("href"))));
window.addEventListener("hashchange", () => navigate(location.hash));

function renderOverview(data) {
    const updates=data.client_updates||[], summary=data.attack_summary||{}, final=data.final_metrics||{};
    const accepted=updates.filter(row=>row.status==="Accepted").length, rejected=updates.filter(row=>row.status==="Rejected").length;
    const participations=(data.participation_rows||[]).filter(row=>row.Participated);
    const participants=[...new Set(participations.map(row=>row.Client))];
    const totalEnergy=(data.energy_history||[]).reduce((sum,row)=>sum+Number(row.total_energy||0),0);
    $("overviewMetrics").innerHTML=[
        card("CONFIGURED CLIENTS",data.status==="Idle"?"5":"5","Virtual IoT client representations"),
        card("ACTIVE / PARTICIPATING",participants.length?String(participants.length):"Not available","Unique clients in available participation log"),
        card("CURRENT ROUND",data.current_round||"0","of "+(data.total_rounds||5)),
        card("GLOBAL ACCURACY",finite(final.Accuracy)?percent(final.Accuracy):"Not available","Independent test evaluation"),
        card("PRECISION",finite(final.Precision)?percent(final.Precision):"Not available","Final round model"),
        card("RECALL",finite(final.Recall)?percent(final.Recall):"Not available","Final round model"),
        card("F1-SCORE",finite(final.F1_Score)?percent(final.F1_Score):"Not available","Final round model"),
        card("FALSE POSITIVE RATE",finite(final.False_Positive_Rate)?percent(final.False_Positive_Rate):"Not available","Final round model"),
        card("MALICIOUS DETECTED",summary.malicious_updates??"Not available","From configured attack simulation"),
        card("MALICIOUS REJECTED",summary.malicious_blocked??"Not available","Security decisions"),
        card("MALICIOUS ACCEPTED",summary.malicious_updates!==undefined?summary.malicious_updates-summary.malicious_blocked:"Not available","Malicious updates not rejected"),
        card("DETECTION RATE",percent(summary.blocking_rate),"Malicious updates rejected"),
        card("HONEST FALSE REJECTION",percent(summary.false_rejection_rate),"Honest updates rejected"),
        card("TOTAL SIMULATED ENERGY",number(totalEnergy,2),"Illustrative simulation units"),
        card("ACCEPTED UPDATES",accepted,"Trusted model updates"),
        card("REJECTED UPDATES",rejected,"Excluded from aggregation",rejected>0)
    ].join("");
    $("heroStatus").textContent=data.status ? String(data.status)+" / "+(data.attack_type==="none"?"BENIGN":String(data.attack_type).toUpperCase()) : "Not available";
    $("lastUpdate").textContent=data.updated_at?"Last successful update: "+time(data.updated_at):"No successful backend update";
    $("roundChip").textContent=`ROUND ${data.current_round||0} / ${data.total_rounds||5}`;
    $("systemStatus").textContent="STATUS / "+String(data.status||"NOT CONNECTED").toUpperCase();

    renderTraffic(data);
}

function renderTraffic(data) {
    const summary=data.traffic_summary||{}, batches=data.traffic_batches||[], clientResults=data.client_traffic_results||[];
    const executed=data.status==="Completed";
    $("threatMetrics").innerHTML=[
        card("RECORDS PROCESSED",executed?summary.records_processed:"Not available","Independent test dataset replay"),
        card("NORMAL TRAFFIC",executed?summary.normal_detected:"Not available","Model-predicted label 0"),
        card("MALICIOUS / DDoS",executed?summary.malicious_detected:"Not available","Model-predicted label 1"),
        card("MEAN CONFIDENCE",executed&&finite(summary.mean_confidence)?percent(summary.mean_confidence):"Not available","Available if predict_proba is supported")
    ].join("");
    $("trafficSummary").innerHTML=[
        `<div><span>Processing mode</span><strong>${executed?"Independent test dataset replay":"Not available"}</strong></div>`,
        `<div><span>Records processed</span><strong>${executed?summary.records_processed:"Not available"}</strong></div>`,
        `<div><span>Predicted normal</span><strong>${executed?summary.normal_detected:"Not available"}</strong></div>`,
        `<div><span>Predicted DDoS</span><strong>${executed?summary.ddos_detected:"Not available"}</strong></div>`,
        `<div><span>Mean confidence</span><strong>${executed&&finite(summary.mean_confidence)?percent(summary.mean_confidence):"Not available"}</strong></div>`
    ].join("");
    $("trafficBatchTable").innerHTML=batches.length?batches.map(row=>`<tr><td>${row.batch}</td><td>${escapeHtml(row.source)}</td><td>${row.records_processed}</td><td>${row.predicted_normal}</td><td>${row.predicted_ddos}</td><td>${finite(row.mean_confidence)?percent(row.mean_confidence):"Not available"}</td></tr>`).join(""):`<tr><td colspan="6" class="empty">No traffic classification results.</td></tr>`;
    $("clientTrafficTable").innerHTML=clientResults.length?clientResults.map(row=>`<tr><td>${escapeHtml(row.client)}</td><td>${row.records_processed}</td><td>${row.actual_normal}</td><td>${row.actual_ddos}</td><td>${row.predicted_normal}</td><td>${row.predicted_ddos}</td><td>${finite(row.mean_confidence)?percent(row.mean_confidence):"Not available"}</td></tr>`).join(""):`<tr><td colspan="7" class="empty">No client traffic results.</td></tr>`;
    if($("intelNormal"))$("intelNormal").textContent=executed?String(summary.normal_detected):"Not available";
    if($("intelDdos"))$("intelDdos").textContent=executed?String(summary.ddos_detected):"Not available";
}

function renderPerformance(data) {
    const rows=data.round_metrics||[];
    $("performanceEmpty").style.display=rows.length?"none":"block";
    const labels=rows.map(row=>"Round "+row.round);
    ["performanceChart","learningChart"].forEach(id=>{ if($(id)) $(id).style.display=rows.length?"block":"none"; });
    if(charts.performance){charts.performance.data.labels=labels;["accuracy","precision","recall","f1"].forEach((key,i)=>charts.performance.data.datasets[i].data=rows.map(row=>row[key]));charts.performance.update("none");}
    if(charts.learning){charts.learning.data.labels=labels;["accuracy","precision","recall","f1"].forEach((key,i)=>charts.learning.data.datasets[i].data=rows.map(row=>row[key]));charts.learning.update("none");}
    $("roundTable").innerHTML=rows.length?rows.map(row=>`<tr><td>${row.round}</td><td>${percent(row.accuracy)}</td><td>${percent(row.precision)}</td><td>${percent(row.recall)}</td><td>${percent(row.f1)}</td><td>${percent(row.false_positive_rate)}</td></tr>`).join(""):`<tr><td colspan="6" class="empty">No round metrics.</td></tr>`;
}

function renderDecisions(data) {
    const updates=data.client_updates||[], accepted=updates.filter(row=>row.status==="Accepted").length,rejected=updates.filter(row=>row.status==="Rejected").length;
    $("decisionEmpty").style.display=updates.length?"none":"block"; if($("decisionChart"))$("decisionChart").style.display=updates.length?"block":"none";
    if(charts.decision){charts.decision.data.datasets[0].data=[accepted,rejected];charts.decision.update("none");}
    const latest=updates.slice(-15).reverse();
    $("flowTable").innerHTML=latest.length?latest.map(row=>`<tr><td>${row.round}</td><td>${escapeHtml(row.client)}</td><td>${number(row.norm,4)}</td><td>${number(row.threshold,4)}</td><td class="${row.status==="Accepted"?"status-ok":"status-bad"}">${escapeHtml(row.status)}</td></tr>`).join(""):`<tr><td colspan="5" class="empty">No update data.</td></tr>`;
    $("securityTable").innerHTML=latest.length?latest.map(row=>`<tr><td>${row.round}</td><td>${escapeHtml(row.client)}</td><td>${row.is_malicious?"Yes":"No"}</td><td>${number(row.norm,4)}</td><td>${number(row.threshold,4)}</td><td class="${row.status==="Accepted"?"status-ok":"status-bad"}">${escapeHtml(row.status)}</td></tr>`).join(""):`<tr><td colspan="6" class="empty">No security decisions.</td></tr>`;
}

function renderSecurity(data) {
    const summary=data.attack_summary||{};
    $("securityMetrics").innerHTML=card("MALICIOUS UPDATES",summary.malicious_updates??"Not available","Configured malicious clients")+card("MALICIOUS BLOCKED",summary.malicious_blocked??"Not available","Rejected by backend")+card("HONEST UPDATES",summary.honest_updates??"Not available","Non-malicious simulation")+card("HONEST FALSE REJECTED",summary.honest_rejected??"Not available","False rejection rate "+percent(summary.false_rejection_rate));
    $("attackContext").innerHTML=`<div><span>Attack type</span><strong>${data.attack_type==="none"?"Benign / no attack":escapeHtml(data.attack_type||"Not available")}</strong></div><div><span>Malicious clients</span><strong>${(data.malicious_clients||[]).join(", ")||"None"}</strong></div><div><span>Security-aware aggregation</span><strong>${data.security_aware?"Enabled":"Disabled"}</strong></div><div><span>Energy-aware selection</span><strong>${data.energy_aware?"Enabled":"Disabled"}</strong></div>`;
    const latest=(data.client_updates||[]).slice(-1)[0];
    $("decisionExplain").innerHTML=latest?`<div><span>Latest client</span><strong>${escapeHtml(latest.client)}</strong></div><div><span>Update norm</span><strong>${number(latest.norm,4)}</strong></div><div><span>Norm threshold</span><strong>${number(latest.threshold,4)}</strong></div><div><span>Decision</span><strong class="${latest.status==="Accepted"?"status-ok":"status-bad"}">${escapeHtml(latest.status)}</strong></div><div><span>Reason</span><strong>${latest.status==="Rejected"?"The backend rejected the update and excluded it from aggregation.":"The backend accepted the update for trusted aggregation."}</strong></div>`:`<div><span>Decision evidence</span><strong>Not available</strong></div>`;
}

function renderClients(data) {
    const ids=["client1","client2","client3","client4","client5"], updates=data.client_updates||[], participation=data.participation_rows||[];
    $("clientCards").innerHTML=ids.map(id=>{
        const rows=updates.filter(row=>row.client===id), latest=rows.slice(-1)[0], participating=participation.some(row=>String(row.Client||row.client||"").toLowerCase()===id&&row.Participated);
        return `<div class="client-card"><h4>${id.toUpperCase()}</h4><span>Representation: Virtual IoT client</span><span>Latest status: ${latest?escapeHtml(latest.status):"Waiting"}</span><span>Updates observed: ${rows.length}</span><span>Participation: ${participation.length?(participating?"Participated":"Not selected"):"Not available"}</span></div>`;
    }).join("");
    $("clientTable").innerHTML=ids.map(id=>{
        const rows=updates.filter(row=>row.client===id), latest=rows.slice(-1)[0];
        return `<tr><td>${id.toUpperCase()}</td><td>${rows.length}</td><td>${rows.filter(row=>row.status==="Accepted").length}</td><td>${rows.filter(row=>row.status==="Rejected").length}</td><td class="${latest?(latest.status==="Accepted"?"status-ok":"status-bad"):""}">${latest?escapeHtml(latest.status):"Waiting"}</td></tr>`;
    }).join("");
}

function renderEnergy(data) {
    const rows=data.energy_history||[], participations=data.participation_rows||[];
    const total=rows.reduce((sum,row)=>sum+Number(row.total_energy||0),0);
    $("energyMetrics").innerHTML=card("TOTAL SIMULATED ENERGY",number(total,2),"Illustrative simulation units")+card("ENERGY-AWARE",data.energy_aware?"Enabled":"Disabled","Selection policy")+card("ENERGY ROUNDS",rows.length||"0","Recorded histories")+card("CONFIGURED CLIENTS","5","Simulated budgets");
    if(charts.energy){charts.energy.data.labels=rows.map(row=>"Round "+row.round);charts.energy.data.datasets[0].data=rows.map(row=>row.total_energy||0);charts.energy.update("none");}
    const remaining={};
    (data.events||[]).filter(event=>event.type==="energy").forEach(event=>{if(event.details?.client)remaining[event.details.client]=event.details.energy_remaining;});
    $("energyConfig").innerHTML=Object.keys(remaining).length?Object.entries(remaining).map(([id,value])=>`<div><span>${escapeHtml(id)}</span><strong>${number(value,2)} simulated units</strong></div>`).join(""):`<div><span>Configured state</span><strong>Available only after experiment</strong></div>`;
    $("participationTable").innerHTML=participations.length?participations.map(row=>`<tr><td>${row.Round}</td><td>${escapeHtml(row.Client)}</td><td>${row.Participated?"Yes":"No"}</td><td>${number(row.Energy_Used,2)}</td><td>${number(row.Energy_Remaining,2)}</td></tr>`).join(""):`<tr><td colspan="5" class="empty">No participation data.</td></tr>`;
}

function renderLearning(data) {
    const final=data.final_metrics||{};
    $("learningState").innerHTML=`<div><span>Status</span><strong>${escapeHtml(data.status||"Not available")}</strong></div><div><span>Current round</span><strong>${data.current_round||0}</strong></div><div><span>Total rounds</span><strong>${data.total_rounds||5}</strong></div><div><span>Strategy</span><strong>${data.security_aware?(data.energy_aware?"Security + Energy-aware FedAvg":"Security-aware FedAvg"):"Standard FedAvg"}</strong></div>`;
    $("explainMetrics").innerHTML=`<div><span>Accuracy</span><strong>${finite(final.Accuracy)?percent(final.Accuracy):"Not available"}</strong></div><div><span>Precision</span><strong>${finite(final.Precision)?percent(final.Precision):"Not available"}</strong></div><div><span>Recall</span><strong>${finite(final.Recall)?percent(final.Recall):"Not available"}</strong></div><div><span>F1-score</span><strong>${finite(final.F1_Score)?percent(final.F1_Score):"Not available"}</strong></div>`;
}

function renderLogs(data) {
    const events=data.events||[], query=$("logSearch").value.toLower?.toLowerCase()||"", filtered=events.filter(event=>(event.message+" "+event.type).toLowerCase().includes(query)).slice().reverse();
    $("eventTable").innerHTML=filtered.length?filtered.map(event=>`<tr><td>${time(event.time)}</td><td>${escapeHtml(event.type)}</td><td>${escapeHtml(event.message)}</td></tr>`).join(""):`<tr><td colspan="3" class="empty">No matching audit events.</td></tr>`;
    $("flowEvents").innerHTML=events.filter(event=>["transfer","accepted","blocked","energy","complete"].includes(event.type)).slice(-20).reverse().map(event=>`<div class="event-item"><strong>${escapeHtml(event.message)}</strong><small>${time(event.time)} · ${escapeHtml(event.type)}</small></div>`).join("")||`<div class="empty">No events received.</div>`;
}

function renderReports(data) {
    const final=data.final_metrics||{}, complete=data.status==="Completed";
    $("reportMetrics").innerHTML=["Accuracy","Precision","Recall","F1_Score","False_Positive_Rate"].map(key=>`<div><span>${key.replaceAll("_"," ")}</span><strong>${finite(final[key])?percent(final[key]):"Not available"}</strong></div>`).join("");
    $("downloadCsv").disabled=!complete;$("downloadJson").disabled=!complete;
    $("reportHint").textContent=complete?"Experiment completed. Download the actual experiment report.":"Complete an experiment to enable report downloads.";
}

function renderTopology(data) {
    if(window.renderTopologyState)window.renderTopologyState(data);
    $("topologyDetail").innerHTML=`<div class="empty">Select a client node or aggregation server.</div>`;
}

window.selectTopologyObject=function(object){
    if(object.kind==="server"){$("topologyDetail").innerHTML=`<h4>Federated Learning Server</h4><div class="data-list"><div><span>Role</span><strong>Global aggregation</strong></div><div><span>Current round</span><strong>${stateData?.current_round||0}</strong></div><div><span>Status</span><strong>${escapeHtml(stateData?.status||"Not available")}</strong></div></div>`;return;}
    if(object.kind==="security"){$("topologyDetail").innerHTML=`<h4>Security Validation Point</h4><div class="data-list"><div><span>Method</span><strong>Robust leave-one-out validation</strong></div><div><span>Security-aware</span><strong>${stateData?.security_aware?"Enabled":"Disabled"}</strong></div></div>`;return;}
    const id=object.id,updates=(stateData?.client_updates||[]).filter(row=>row.client===id),latest=updates.slice(-1)[0];
    $("topologyDetail").innerHTML=`<h4>${id.toUpperCase()}</h4><div class="data-list"><div><span>Representation</span><strong>Virtual IoT client</strong></div><div><span>Latest status</span><strong>${latest?escapeHtml(latest.status):"Waiting"}</strong></div><div><span>Accepted updates</span><strong>${updates.filter(row=>row.status==="Accepted").length}</strong></div><div><span>Rejected updates</span><strong>${updates.filter(row=>row.status==="Rejected").length}</strong></div><div><span>Latest norm</span><strong>${latest?number(latest.norm,4):"Not available"}</strong></div><div><span>Latest threshold</span><strong>${latest?number(latest.threshold,4):"Not available"}</strong></div></div>`;
};

async function refresh() {
    try {
        const data=await api("/api/state");
        stateData=data;
        renderOverview(data);renderPerformance(data);renderDecisions(data);renderSecurity(data);renderClients(data);renderEnergy(data);renderLearning(data);renderLogs(data);renderReports(data);renderTopology(data);
        $("connectionText").textContent="Backend connected";document.querySelector(".status-dot").style.background="#35dda0";
        $("controlMessage").textContent=data.error?`Training error: ${data.error}`:`Experiment status: ${data.status||"Idle"}`;
        $("startBtn").disabled=["Starting","Loading data","Running"].includes(data.status);
        $("systemConfig").innerHTML=`<div><span>Backend connection</span><strong>Connected</strong></div><div><span>Backend status</span><strong>${escapeHtml(data.status||"Idle")}</strong></div><div><span>Last update</span><strong>${time(data.updated_at)}</strong></div><div><span>Security-aware</span><strong>${data.security_aware?"Enabled":"Disabled"}</strong></div>`;
    } catch(error) {
        $("connectionText").textContent="Backend unavailable";document.querySelector(".status-dot").style.background="#ff657b";
        $("systemStatus").textContent="STATUS / BACKEND OFFLINE";$("controlMessage").textContent=error.message;
    }
}

$("attackSelect").addEventListener("change",()=>{
    const benign=$("attackSelect").value==="none";[...$("maliciousSelect").options].forEach(option=>option.disabled=benign);$("attackScale").disabled=benign||$("attackSelect").value!=="scale";
});
$("startBtn").addEventListener("click",async()=>{
    const attack=$("attackSelect").value, malicious=[...$("maliciousSelect").selectedOptions].map(option=>option.value);
    if(attack!=="none"&&!malicious.length){$("controlMessage").textContent="Select at least one malicious client.";return;}
    try{$("startBtn").disabled=true;$("controlMessage").textContent="Submitting experiment...";
        await api("/api/start",{method:"POST",body:JSON.stringify({
            attack,
            malicious_clients:attack==="none"?[]:malicious,
            attack_scale:Number($("attackScale").value)||50,
            energy_aware:$("energyAware").checked,
            security_aware:$("strategySelect").value==="security"
        })});
        await refresh();
    }catch(error){$("controlMessage").textContent=error.message;$("startBtn").disabled=false;}
});
$("resetBtn").addEventListener("click",async()=>{try{await api("/api/reset",{method:"POST"});await refresh();}catch(error){$("controlMessage").textContent=error.message;}});
$("downloadCsv").addEventListener("click",()=>window.location.href="/api/report.csv");
$("downloadJson").addEventListener("click",()=>window.location.href="/api/report.json");
$("logSearch").addEventListener("input",()=>stateData&&renderLogs(stateData));

initializeCharts();navigate(location.hash||"#overview");refresh();setInterval(refresh,1200);
