import React, { useEffect, useRef, useState } from 'react';
import { api, resultPath } from './api.js';

const glyphs = { scan: 'M3 9V3h6 M15 3h6v6 M21 15v6h-6 M9 21H3v-6 M8 12h8', dashboard: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z', film: 'M3 4h18v16H3z M7 4v16 M17 4v16 M3 9h4 M3 15h4 M17 9h4 M17 15h4', upload: 'M12 16V3 M7 8l5-5 5 5 M4 16v5h16v-5', chart: 'M3 3v18h18 M7 17v-6 M12 17V6 M17 17v-9', camera: 'M3 6h5l2-3h4l2 3h5v15H3z M16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0', file: 'M5 3h10l4 4v14H5z M14 3v5h5 M8 12h8 M8 16h8', info: 'M12 10v7 M12 7h.01 M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0', chip: 'M6 6h12v12H6z M9 9h6v6H9z M9 3v3 M15 3v3 M9 18v3 M15 18v3 M3 9h3 M3 15h3 M18 9h3 M18 15h3', play: 'M8 4l12 8-12 8z', download: 'M12 3v12 M7 10l5 5 5-5 M4 17v4h16v-4', clock: 'M12 6v6l4 2 M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0', refresh: 'M20 7a9 9 0 1 0 1 8 M20 2v6h-6' };
function Icon({name, size=20}) { return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={glyphs[name] || glyphs.info}/></svg>; }
const nav = [['Dashboard','dashboard'],['Video library','film'],['Upload','upload'],['Analytics','chart'],['Evidence','camera'],['Reports','file'],['About','info']];
const pct = x => Number.isFinite(x) ? `${(x*100).toFixed(1)}%` : '—';
const number = x => Number.isFinite(x) ? x.toLocaleString() : '—';
const seconds = x => Number.isFinite(x) ? `${x.toFixed(1)} s` : '—';
const sameVideo = (a,b) => a?.filename===b?.filename && a?.source===b?.source;
function Panel({title, sub, children, className=''}) { return <section className={`panel ${className}`}><div className="panel-heading"><h2>{title}</h2>{sub && <p>{sub}</p>}</div>{children}</section>; }
function Stat({label,value,icon,detail}) {return <div className="stat panel"><div className="stat-top"><span>{label}</span><Icon name={icon}/></div><strong>{value}</strong><small>{detail}</small></div>}
function Video({url,label,videoKey}) { const [failed,setFailed]=useState(false); useEffect(()=>setFailed(false),[url,videoKey]); return <div className="video-block"><div className="video-label"><Icon name="film" size={16}/>{label}</div>{url ? <><video key={`${url}-${videoKey}`} src={url} controls playsInline preload="metadata" onError={()=>setFailed(true)}/>{failed && <p className="notice">Browser cannot play this file. Convert it to H.264 or <a href={url} download>download the video</a>.</p>}</> : <div className="empty video-empty"><Icon name="film" size={30}/><span>No processed video loaded</span></div>}</div> }
function Empty({children}) {return <div className="empty">{children}</div>}

function JobProgress({job}) {
  if (!job) return null;

  const running = ['queued', 'processing'].includes(job.status);
  const stage = job.stage || job.status;
  const progress = Number.isFinite(job.progress)
    ? Math.max(0, Math.min(100, job.progress))
    : job.status === 'completed' ? 100 : 0;
  const current = Number.isFinite(job.current_frame) ? job.current_frame : 0;
  const total = Number.isFinite(job.total_frames) ? job.total_frames : 0;
  const unknown = running && (
    !Number.isFinite(job.progress) || (stage === 'detection' && total <= 0)
  );
  const stageLabels = {
    queued: 'Waiting in queue',
    initializing: 'Initializing inspection engine',
    detection: 'AI detection and tracking',
    cached: 'Reusing cached AI results',
    rendering: 'Rendering video and screenshots',
    encoding: 'H.264 video encoding',
    reporting: 'Generating analytics and reports',
    completed: 'Inspection completed',
    failed: 'Inspection failed'
  };

  return (
    <div className={`job ${job.status}`} role="status">
      <div className="job-status-line">
        <span className="dot" />
        <b>{job.status}</b>
        <span>{job.message}</span>
      </div>
      <div className="job-progress-heading">
        <span>{stageLabels[stage] || 'Processing inspection'}</span>
        <strong>{unknown ? 'Working…' : `${progress.toFixed(0)}%`}</strong>
      </div>
      {unknown ? (
        <div className="indeterminate" aria-label="Processing progress unavailable" />
      ) : (
        <div className="job-progress-track" role="progressbar"
             aria-label="Inspection progress" aria-valuemin={0}
             aria-valuemax={100} aria-valuenow={progress}>
          <div className="job-progress-fill" style={{ width: `${progress}%` }} />
        </div>
      )}
      <div className="job-progress-meta">
        <span>{total > 0 ? `Frame ${number(current)} / ${number(total)}` : current > 0 ? `${number(current)} frames processed` : '—'}</span>
        <span>{stage === 'encoding' || stage === 'reporting'
          ? 'Finalizing output'
          : stage === 'cached' ? 'No new AI inference'
          : 'Stage-weighted progress'}</span>
      </div>
      <div className="job-progress-stages">
        <span className={progress >= 80 ? 'done' : stage === 'detection' ? 'current' : ''}>AI analysis</span>
        <span className={progress >= 95 ? 'done' : stage === 'rendering' ? 'current' : ''}>Rendering</span>
        <span className={job.status === 'completed' ? 'done' : ['encoding', 'reporting'].includes(stage) ? 'current' : ''}>Export & reports</span>
      </div>
    </div>
  );
}


export default function App(){
  const [page,setPage]=useState('Dashboard');
  const [health,setHealth]=useState(null),[videos,setVideos]=useState([]),[selected,setSelected]=useState(null);
  const [mode,setMode]=useState('30'),[force,setForce]=useState(false),[result,setResult]=useState(null);
  const [job,setJob]=useState(null),[busy,setBusy]=useState(false),[uploading,setUploading]=useState(false),[loading,setLoading]=useState(true);
  const [error,setError]=useState(''),[message,setMessage]=useState(''),[revision,setRevision]=useState(0),[query,setQuery]=useState(''),[drag,setDrag]=useState(false);
  const [activeImage,setActiveImage]=useState(null);
  const fileRef=useRef(null), jobRequest=useRef(null), resultRequest=useRef(0);
  const frames=mode==='full'?null:Number(mode);
  const summary=result?.report?.summary, tracks=result?.report?.potholes || [];
  const active=busy || uploading || ['queued','processing'].includes(job?.status);

  async function refresh(){
    const [h,v]=await Promise.allSettled([api('/api/health'),api('/api/videos')]);
    setHealth(h.status==='fulfilled'?h.value:null);
    if(v.status==='fulfilled'){
      const list=v.value.videos || [];setVideos(list);
      setSelected(old=>list.find(item=>sameVideo(item,old)) || list.find(item=>item.filename==='road_04.mp4'&&item.source==='testing') || list[0] || null);
    } else {setError(v.reason.message+' — check that FastAPI is running on port 8000.');}
    setLoading(false);
  }
  useEffect(()=>{refresh();},[]);
  async function loadExisting(video=selected,limit=frames){
    if(!video)return;
    const id=++resultRequest.current;
    setResult(null);setError('');setMessage('Loading existing results…');
    try{const data=await api(resultPath(video,limit));if(id===resultRequest.current){setResult(data);setRevision(x=>x+1);setMessage('Existing results loaded. No AI inference required.');}}
    catch(e){if(id===resultRequest.current){setMessage(e.status===404?'No results for this selection yet. Start an inspection when ready.':'');if(e.status!==404)setError(e.message);}}
  }
  useEffect(()=>{if(selected)loadExisting(selected,frames);else setResult(null);return ()=>{resultRequest.current++;};},[selected?.filename,selected?.source,mode]);
  useEffect(()=>{
    if(!job?.job_id || !['queued','processing'].includes(job.status))return;
    let stopped=false, timer;
    const poll=async()=>{
      try{
        const next=await api(`/api/jobs/${job.job_id}`);if(stopped)return;
        setJob(next);
        if(next.status==='completed'){
          resultRequest.current++;setResult(next.result);setRevision(x=>x+1);setError('');setMessage('Inspection complete. Results and evidence are ready.');refresh();
        } else if(next.status==='failed'){setError(next.message || 'Processing failed.');}
        else timer=setTimeout(poll,1500);
      }catch(e){if(!stopped){if(e.status===404){setJob(old=>({...old,status:'failed',stage:'failed',message:'Job not found. The backend may have restarted.'}));setError('Job not found. The backend may have restarted.');}else{setError(`Status check failed: ${e.message}. Retrying…`);timer=setTimeout(poll,3000);}}}
    };
    timer=setTimeout(poll,800);return()=>{stopped=true;clearTimeout(timer);};
  },[job?.job_id,job?.status]);
  async function start(){
    if(!selected||active||jobRequest.current)return;
    jobRequest.current=true;setBusy(true);setError('');setMessage('');setJob(null);resultRequest.current++;
    try{const j=await api('/api/process',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({filename:selected.filename,source:selected.source,max_frames:frames,force})});setJob(j);}
    catch(e){setError(e.message);}finally{setBusy(false);jobRequest.current=null;}
  }
  async function upload(file){
    if(!file||active)return;
    if(!/\.mp4$/i.test(file.name)||file.size===0||file.size>500*1024*1024){setError('Select a non-empty MP4 video no larger than 500 MB.');return;}
    setUploading(true);setError('');setMessage('Uploading video…');
    try{const form=new FormData();form.append('file',file);const item=await api('/api/upload',{method:'POST',body:form});setVideos(old=>[...old,item]);setSelected(item);setJob(null);setPage('Dashboard');setMessage('Upload complete. Choose inspection mode.');}
    catch(e){setError(e.message);setMessage('');}finally{setUploading(false);if(fileRef.current)fileRef.current.value='';}
  }
  function choose(video){if(active)return;setSelected(video);setJob(null);setPage('Dashboard');}
  const download=(url,text)=> <a className="button secondary" href={url} download><Icon name="download" size={17}/>{text}</a>;
  const stats= <div className="stats"><Stat label="Estimated potholes" value={number(summary?.estimated_unique_potholes)} icon="scan" detail="Confirmed track estimate"/><Stat label="Frames analyzed" value={number(summary?.total_frames)} icon="film" detail={summary?`${seconds(summary.duration_seconds)} of footage`:'Awaiting inspection'}/><Stat label="Mean confidence" value={summary?.total_detections?pct(summary.average_confidence):'—'} icon="chart" detail="Detection confidence, not accuracy"/><Stat label="AI processing FPS" value={number(summary?.average_processing_fps)} icon="chip" detail="Original cached inference speed"/></div>;
  const comparison=<Panel title="Inspection playback" sub={selected?`${selected.filename} · ${mode==='full'?'Full video':`${frames}-frame preview`}`:'Select a road video'}><div className="video-grid"><Video url={result?.original_video_url || selected?.url} label="Original footage" videoKey={revision}/><Video url={result?.processed_video_url} label="AI-annotated output" videoKey={revision}/></div>{result&&<div className="actions">{download(result.processed_video_url,'Download processed video')}</div>}</Panel>;
  const inspection=<Panel title="Inspection controls" sub="Choose a video and reuse saved results or run an inspection."><div className="controls"><label>Video<select disabled={active||loading} value={selected?`${selected.source}/${selected.filename}`:''} onChange={e=>{const v=videos.find(x=>`${x.source}/${x.filename}`===e.target.value);setSelected(v);setJob(null);}}><option value="" disabled>Select video</option>{videos.map(v=><option key={`${v.source}/${v.filename}`} value={`${v.source}/${v.filename}`}>{v.filename} ({v.source})</option>)}</select></label><label>Processing mode<select disabled={active} value={mode} onChange={e=>{setMode(e.target.value);setJob(null);}}><option value="30">Quick preview · 30 frames</option><option value="50">Preview · 50 frames</option><option value="full">Full video</option></select></label></div><label className="check"><input type="checkbox" checked={force} disabled={active} onChange={e=>setForce(e.target.checked)}/> Force new AI inference (normally leave unchecked)</label><div className="actions"><button className="button primary" onClick={start} disabled={!selected||active}><Icon name="play" size={17}/>{active?'Working…':'Start inspection'}</button><button className="button secondary" disabled={!selected||active} onClick={()=>loadExisting()}><Icon name="refresh" size={17}/> Load existing results</button></div><JobProgress job={job}/></Panel>;
  const evidence=<Panel title="Pothole evidence" sub="Highest-confidence crop for each reported track"><div className="evidence-tools"><input placeholder="Search track ID…" value={query} onChange={e=>setQuery(e.target.value)}/><span>{tracks.filter(t=>t.screenshot_url).length} saved images</span></div>{tracks.length?<div className="evidence-grid">{tracks.filter(t=>String(t.track_id).includes(query.trim())).map(t=><article className="evidence-card" key={t.track_id}>{t.screenshot_url?<button className="image-button" onClick={()=>setActiveImage(t)} aria-label={`View pothole ${t.track_id}`}><img src={t.screenshot_url} alt={`Pothole track ${t.track_id}`} loading="lazy"/></button>:<div className="empty image-empty">No crop</div>}<div className="evidence-info"><b>Track #{String(t.track_id).padStart(3,'0')}</b><span className="cyan">{pct(t.best_confidence)}</span><small>First seen {seconds(t.first_seen_seconds)} · {t.frames_detected} frames</small></div></article>)}</div>:<Empty>Load an inspection report to view pothole evidence.</Empty>}</Panel>;
  const analytics=<><div className="two-col"><Panel title="Track confidence distribution" sub="Best confidence per reported track">{tracks.length?<div className="bars">{[[0,.25,'0–25%'],[.25,.5,'25–50%'],[.5,.75,'50–75%'],[.75,1.01,'75–100%']].map(([lo,hi,label])=>{const n=tracks.filter(t=>t.best_confidence>=lo&&t.best_confidence<hi).length;return <div className="bar-row" key={label}><span>{label}</span><div className="bar-track"><i style={{width:`${n/tracks.length*100}%`}}/></div><b>{n}</b></div>})}</div>:<Empty>No track data yet.</Empty>}</Panel><Panel title="Inspection metrics" sub="Calculated from the saved report">{summary?<dl className="metrics">{[['Total frame detections',number(summary.total_detections)],['Maximum visible',number(summary.maximum_visible_potholes)],['Average visible',number(summary.average_visible_potholes)],['Evidence saved',number(summary.screenshots_saved)],['AI processing time',seconds(summary.processing_time_seconds)],['Source resolution',`${summary.width} × ${summary.height}`]].map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>:<Empty>No report loaded.</Empty>}</Panel></div><Panel title="Track details" sub="Estimated identities; tracking fragmentation can inflate counts.">{tracks.length?<div className="table-wrap"><table><thead><tr><th>Track</th><th>First seen</th><th>Last seen</th><th>Frames</th><th>Best confidence</th></tr></thead><tbody>{tracks.map(t=><tr key={t.track_id}><td>#{t.track_id}</td><td>{seconds(t.first_seen_seconds)}</td><td>{seconds(t.last_seen_seconds)}</td><td>{t.frames_detected}</td><td className="cyan">{pct(t.best_confidence)}</td></tr>)}</tbody></table></div>:<Empty>No reported tracks.</Empty>}</Panel></>;
  const reports=<Panel title="Export inspection" sub="Download machine-readable analytics and the annotated video.">{result?<div className="report-list">{[['CSV track report',result.csv_report_url,'Individual track observations'],['JSON inspection report',result.json_report_url,'Summary and all reported tracks'],['Annotated MP4',result.processed_video_url,'Rendered inspection video']].map(([label,url,desc])=><div className="report-row" key={label}><Icon name="file" size={24}/><div><b>{label}</b><small>{desc}</small></div>{download(url,'Download')}</div>)}</div>:<Empty>No report loaded.</Empty>}</Panel>;
  const system=<Panel title="System overview" sub="Live backend health"><dl className="metrics">{[['Backend',health?'Online':'Unavailable'],['GPU',health?.gpu_name || (health?'Not available':'—')],['Detection',health?.detection_model || '—'],['Tracking',health?.tracking_model || '—'],['Videos available',videos.length]].map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl></Panel>;
  return <div className="shell"><aside className="sidebar"><div className="brand"><div className="brand-icon"><Icon name="scan" size={27}/></div><div><b>RoadVision <span>AI</span></b><small>ROAD INTELLIGENCE</small></div></div><div className="nav-heading">WORKSPACE</div><nav>{nav.map(([name,icon])=><button key={name} className={page===name?'selected':''} onClick={()=>setPage(name)}><Icon name={icon}/>{name}</button>)}</nav><div className="sidebar-bottom"><div className="engine"><Icon name="chip"/><div><b>Vision engine</b><small>YOLOv8s · SAHI · BoT-SORT</small></div></div><small>Developed by Muhammad Ali</small><small>Local inspection workspace · v1.0</small></div></aside><main><header className="topbar"><div><span className="eyebrow">ROAD INSPECTION WORKSPACE</span><h1>{page==='Dashboard'?'Inspection dashboard':page}</h1></div><div className="top-actions"><span className={`status ${health?'online':'offline'}`}><i/>{health?'System online':'Backend offline'}</span><button className="icon-button" title="Refresh system" aria-label="Refresh system" onClick={refresh} disabled={active}><Icon name="refresh"/></button></div></header><div className="content">{error&&<div className="alert" role="alert">{error}<button onClick={()=>setError('')} aria-label="Dismiss error">×</button></div>}{message&&<div className="notice" role="status">{message}</div>}{page==='Dashboard'&&<><section className="hero"><div><span className="eyebrow cyan">COMPUTER VISION / INFRASTRUCTURE</span><h2>See the damage.<br/><em>Understand the road.</em></h2><p>AI-assisted pothole detection, tracking and evidence collection in a single workspace.</p></div><div className="hero-art" aria-hidden="true"><Icon name="scan" size={104}/></div></section>{stats}{inspection}{comparison}<div className="two-col">{system}{reports}</div></>}{page==='Video library'&&<Panel title="Available footage" sub="Testing videos and your uploads"><div className="library">{videos.map(v=><article className="library-card" key={`${v.source}/${v.filename}`}><div className="library-icon"><Icon name="film" size={32}/></div><div><h3>{v.filename}</h3><small>{v.source} · {v.size_mb} MB</small></div><button className="button secondary" onClick={()=>choose(v)} disabled={active}>Open</button></article>)}</div>{!videos.length&&<Empty>No videos found.</Empty>}</Panel>}{page==='Upload'&&<Panel title="Upload a road video" sub="MP4 · maximum 500 MB"><div className={`dropzone ${drag?'drag':''}`} onDragOver={e=>{e.preventDefault();setDrag(true);}} onDragLeave={()=>setDrag(false)} onDrop={e=>{e.preventDefault();setDrag(false);upload(e.dataTransfer.files[0]);}}><Icon name="upload" size={42}/><h3>Drop your video here</h3><p>Choose original, unannotated road footage.</p><input ref={fileRef} type="file" accept="video/mp4,.mp4" hidden onChange={e=>upload(e.target.files[0])}/><button className="button primary" disabled={active} onClick={()=>fileRef.current.click()}>{uploading?'Uploading…':'Browse files'}</button></div></Panel>}{page==='Analytics'&&<>{stats}{analytics}</>}{page==='Evidence'&&evidence}{page==='Reports'&&reports}{page==='About'&&<><Panel title="RoadVision AI" sub="Developed by Muhammad Ali"><p>An AI-assisted road inspection project that uses pretrained pothole detection without additional fine-tuning.</p><div className="pipeline">{['Original video','YOLOv8s + SAHI','BoT-SORT tracking','JSON detection cache','Video + evidence + reports'].map((x,i)=><React.Fragment key={x}>{i>0&&<span>→</span>}<b>{x}</b></React.Fragment>)}</div><p className="muted">Counts are estimates based on tracking IDs. Confidence scores do not measure detection accuracy or pothole depth. This workspace is intended for local use.</p></Panel>{system}</>}</div><footer>ROADVISION AI <span>Designed & developed by Muhammad Ali</span></footer></main>{activeImage&&<div className="modal" role="dialog" aria-modal="true" aria-label="Pothole evidence" onClick={()=>setActiveImage(null)}><div className="modal-content" onClick={e=>e.stopPropagation()}><button className="close" onClick={()=>setActiveImage(null)} aria-label="Close">×</button><img src={activeImage.screenshot_url} alt={`Track ${activeImage.track_id}`}/><h3>Track #{activeImage.track_id} · {pct(activeImage.best_confidence)}</h3>{download(activeImage.screenshot_url,'Download evidence')}</div></div>}</div>;
}
