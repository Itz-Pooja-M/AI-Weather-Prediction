const $ = id => document.getElementById(id);
let statsChart = null;
const weatherText = code => {
  if (code === 0) return "Clear sky"; if ([1,2].includes(code)) return "Mainly clear / partly cloudy";
  if (code === 3) return "Overcast"; if ([45,48].includes(code)) return "Fog";
  if ([51,53,55,56,57].includes(code)) return "Drizzle";
  if ([61,63,65,66,67,80,81,82].includes(code)) return "Rain showers";
  if ([71,73,75,77,85,86].includes(code)) return "Snow";
  if ([95,96,99].includes(code)) return "Thunderstorm"; return "Weather conditions";
};
const iconFor = code => code === 0 ? "☀" : [1,2,3].includes(code) ? "⛅" : [95,96,99].includes(code) ? "⛈" : [61,63,65,80,81,82].includes(code) ? "🌧" : "☁";
function message(id, text, type="") { $(id).textContent=text; $(id).className="message "+type; }
async function loadWeather(){
  const city=$("cityInput").value.trim(); if(!city){message("weatherMessage","Enter a city name first.","error");return;}
  $("searchBtn").disabled=true; $("searchBtn").textContent="Loading...";
  message("weatherMessage","Connecting to Open-Meteo…");
  try{
    const r=await fetch(`/api/weather?city=${encodeURIComponent(city)}`); const d=await r.json();
    if(!r.ok) throw new Error(d.error||"Weather request failed.");
    const c=d.current, day=d.daily;
    $("placeName").textContent=[d.location.name,d.location.admin,d.location.country].filter(Boolean).join(", ");
    $("temperature").innerHTML=`${Math.round(c.temperature_2m)}<small>°C</small>`;
    $("humidity").innerHTML=`${c.relative_humidity_2m}<small>%</small>`;
    $("wind").innerHTML=`${c.wind_speed_10m}<small>km/h</small>`;
    $("pressure").innerHTML=`${Math.round(c.surface_pressure)}<small>hPa</small>`;
    $("weatherCode").textContent=weatherText(c.weather_code);
    $("forecastGrid").innerHTML=day.time.map((date,i)=>`<div class="forecast-day"><div class="day">${new Date(date+"T12:00:00").toLocaleDateString("en",{weekday:"short"})}</div><div class="icon">${iconFor(day.weather_code[i])}</div><strong>${Math.round(day.temperature_2m_max[i])}° / ${Math.round(day.temperature_2m_min[i])}°</strong><small>☂ ${day.precipitation_probability_max[i]??0}%</small><small>${day.precipitation_sum[i]} mm</small></div>`).join("");
    $("alerts").innerHTML=d.alerts.map(a=>`<div class="alert-item ${a.level}"><b>${a.title}</b><p>${a.message}</p></div>`).join("");
    message("weatherMessage",`${d.source}. ${d.note}`,"success");
  }catch(e){message("weatherMessage",e.message,"error");}
  finally{$("searchBtn").disabled=false;$("searchBtn").textContent="Get weather →";}
}
async function analyse(formData=null){
  message("analysisMessage","Processing weather dataset…");
  try{
    const r=await fetch("/api/analysis",{method:formData?"POST":"GET",body:formData||undefined});
    const d=await r.json();if(!r.ok)throw new Error(d.error);
    $("analysisSource").textContent=d.source; message("analysisMessage",`${d.rows} valid rows analysed. ${d.source}`,"success");
    $("statsGrid").innerHTML=Object.entries(d.stats).map(([k,v])=>`<div class="stat-tile"><b>${k.replace("_"," ").toUpperCase()}</b><p>Avg ${v.mean} · Min ${v.min} · Max ${v.max}</p></div>`).join("");
    const labels=Object.keys(d.stats), values=labels.map(k=>d.stats[k].mean);
    if(statsChart)statsChart.destroy();
    statsChart=new Chart($("statsChart"),{type:"bar",data:{labels,datasets:[{label:"Average value",data:values,backgroundColor:"#42d6c3",borderRadius:5}]},options:{responsive:true,plugins:{legend:{display:false}},scales:{x:{ticks:{color:"#b8cdd0"},grid:{display:false}},y:{ticks:{color:"#b8cdd0"},grid:{color:"#24434b"}}}}});
    const corr=d.correlation;let rows=[];
    Object.keys(corr).forEach(a=>Object.keys(corr[a]).forEach(b=>{if(a!==b&&a<b)rows.push(`<div class="corr-row"><span>${a.replace("_"," ")} ↔ ${b.replace("_"," ")}</span><b>${corr[a][b]}</b></div>`)}));
    $("correlation").innerHTML=rows.join("")||"Not enough numeric columns.";
    $("patterns").innerHTML=d.anomalies.length?d.anomalies.map(a=>`<div class="pattern-item"><b>${a.parameter}: unusual observations</b><p>${a.count} row(s) were more than two standard deviations from the sample mean.</p></div>`).join(""):`<div class="pattern-item"><b>No strong statistical outliers detected</b><p>This simple screening does not establish or rule out severe weather events.</p></div>`;
  }catch(e){message("analysisMessage",e.message,"error");}
}
async function trainModels(){
  $("trainBtn").disabled=true;$("trainBtn").textContent="Training models…";
  try{
    const r=await fetch("/api/models");const d=await r.json();if(!r.ok)throw new Error(d.error);
    $("modelsGrid").innerHTML=d.models.map(m=>`<article class="model-card"><div class="eyebrow">MODEL OUTPUT</div><h3>${m.name}</h3><div class="task">${m.task}</div><div class="prediction">${m.prediction}</div><div class="metric-list">${Object.entries(m.metrics).map(([k,v])=>`<div class="metric-pill">${k}<b>${v}</b></div>`).join("")}</div></article>`).join("");
    $("modelsGrid").insertAdjacentHTML("beforeend",`<div class="notice" style="grid-column:1/-1">${d.rows} simulated teaching records. ${d.note}</div>`);
  }catch(e){$("modelsGrid").innerHTML=`<div class="panel">${e.message}</div>`;}
  finally{$("trainBtn").disabled=false;$("trainBtn").textContent="Train & compare models →";}
}
$("searchBtn").addEventListener("click",loadWeather);
$("cityInput").addEventListener("keydown",e=>{if(e.key==="Enter")loadWeather();});
$("sampleBtn").addEventListener("click",()=>analyse());
$("uploadBtn").addEventListener("click",()=>{const f=$("csvFile").files[0];if(!f){message("analysisMessage","Choose a CSV file first.","error");return;}const fd=new FormData();fd.append("file",f);analyse(fd);});
$("trainBtn").addEventListener("click",trainModels);
loadWeather();
