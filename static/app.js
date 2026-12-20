"use strict";
const $ = id => document.getElementById(id);
const chat = $("conversation");
const initialWelcome = $("welcome").cloneNode(true);
let selected = new Set(), docs = [], pending = false, uploading = false, publicDemo = false;
let workspace;
let previousTopic = null, previousScope = null;
const scopeKey = () => [...selected].sort().join(",");
function clearTopic() { previousTopic = null; previousScope = null; }
try { workspace = localStorage.getItem("sourcewise.workspace"); } catch {}
if (!/^[a-f0-9]{64}$/.test(workspace || "")) {
  workspace = Array.from(crypto.getRandomValues(new Uint8Array(32)), b => b.toString(16).padStart(2,"0")).join("");
  try { localStorage.setItem("sourcewise.workspace", workspace); } catch {}
}
async function api(path, options={}) {
  const response = await fetch("/api" + path, {...options, headers: {"X-Workspace-ID":workspace, ...(options.headers || {})}});
  let payload;
  try { payload = await response.json(); } catch { throw new Error("Server returned an unexpected response."); }
  if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "Request failed. Please check your input.");
  return payload;
}
function notice(text, error=false) {
  const n=$("notice"); n.textContent=text; n.hidden=!text; n.className=error?"error":"";
}
function node(tag, cls, text) {
  const el=document.createElement(tag); if(cls) el.className=cls; if(text!==undefined) el.textContent=text; return el;
}
function scope() {
  $("scope").textContent=selected.size ? selected.size+" source"+(selected.size===1?"":"s")+" selected" : "No sources selected";
  $("doc-count").textContent=docs.length+" file"+(docs.length===1?"":"s");
  $("send").disabled=pending || !selected.size;
}
function renderDocs() {
  const container=$("documents"); container.replaceChildren();
  if(!docs.length) container.append(node("p","muted","No documents yet."));
  for(const d of docs) {
    const row=node("div","document");
    const check=node("input");check.type="checkbox";check.checked=selected.has(d.id);check.setAttribute("aria-label","Include "+d.name);
    check.onchange=()=>{if(check.checked)selected.add(d.id);else selected.delete(d.id);clearTopic();scope();};
    const info=node("div","doc-text");const name=node("strong",null,d.name);name.title=d.name;info.append(name,node("small",null,d.chunk_count+" chunks indexed"));
    const remove=node("button","icon-btn","×");remove.type="button";remove.setAttribute("aria-label","Delete "+d.name);
    remove.onclick=async()=>{if(!confirm("Delete "+d.name+" and its indexed passages?"))return;try{await api("/documents/"+d.id,{method:"DELETE"});selected.delete(d.id);clearTopic();await refresh();notice("Document deleted.");}catch(e){notice(e.message,true);}};
    row.append(check,info);if(!publicDemo)row.append(remove);container.append(row);
  }
  scope();
}
async function refresh() {
  const previous=new Set(docs.map(d=>d.id)), oldScope=scopeKey();
  docs=await api("/documents");
  selected=new Set(docs.filter(d=>selected.has(d.id)||!previous.has(d.id)).map(d=>d.id));
  if(scopeKey()!==oldScope)clearTopic();
  renderDocs();
}
async function upload(files) {
  if(uploading||publicDemo)return;
  uploading=true;let success=0,fail=[];
  try{
    for(const file of files){
      notice("Indexing "+file.name+"…");
      try{const fd=new FormData();fd.append("file",file);await api("/documents",{method:"POST",body:fd});success++;}catch(e){fail.push(file.name+": "+e.message);}
    }
    await refresh();
    notice((success?success+" file(s) ready. ":"")+fail.join(" · "),!!fail.length);
  }catch(e){notice(e.message,true);}finally{uploading=false;$("file-input").value="";}
}
async function demo(){
  if(publicDemo)return;
  $("load-demo").disabled=true;
  try{await api("/demo",{method:"POST"});await refresh();notice("Sample knowledge base ready.");}catch(e){notice(e.message,true);}finally{$("load-demo").disabled=false;}
}
$("file-input").addEventListener("change",e=>upload([...e.target.files]));
const drop=$("drop-zone");
drop.addEventListener("keydown",e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();$("file-input").click();}});
for(const event of ["dragenter","dragover"])drop.addEventListener(event,e=>{e.preventDefault();drop.classList.add("drag");});
for(const event of ["dragleave","drop"])drop.addEventListener(event,e=>{e.preventDefault();drop.classList.remove("drag");});
drop.addEventListener("drop",e=>upload([...e.dataTransfer.files]));
$("load-demo").onclick=demo;
function applyPublicWelcome(root){
  if(!publicDemo)return;
  root.querySelector(".eyebrow").textContent="SOURCEWISE · HITESH BALAJI";
  root.querySelector("h1").replaceChildren(document.createTextNode("Ask documents. "),node("em",null,"See the evidence."));
  root.querySelector("p").textContent="Try the same retrieval pipeline used in the full Sourcewise RAG project. Select sample sources, ask a question, then inspect its citations.";
  const steps=root.querySelector(".steps");
  steps.classList.add("public-steps");steps.replaceChildren();
  for(const [title,description] of [["Select a source","Choose from curated public documents."],["Ask a question","Retrieve relevant excerpts."],["Verify the answer","Open citations to inspect evidence."]]){
    const step=node("div");step.append(node("strong",null,title),node("small",null,description));steps.append(step);
  }
  root.querySelector(".suggest-label").textContent="TRY A QUESTION";
  const suggestions=root.querySelector(".suggestions");suggestions.replaceChildren();
  for(const question of ["What is data privacy?","What is hybrid retrieval?","What is supervised learning?"]){
    const button=node("button",null,question);button.dataset.question=question;suggestions.append(button);
  }
}
function bindSuggestions(){chat.querySelectorAll("[data-question]").forEach(button=>button.onclick=async()=>{if(!docs.length)await demo();$("question").value=button.dataset.question;$("question").focus();});}
bindSuggestions();
$("new-chat").onclick=()=>{if(pending)return;clearTopic();chat.replaceChildren(initialWelcome.cloneNode(true));applyPublicWelcome($("welcome"));bindSuggestions();$("question").value="";notice("");$("question").focus();};
function scroll(){chat.scrollTop=chat.scrollHeight;}
function addAnswer(container,result){
  container.replaceChildren();
  const heading=node("div","assistant-header");
  heading.append(node("span","mini-brand","✳"),node("span",null,"Sourcewise"),node("span","mode",result.mode==="llm"?"AI-generated":result.mode==="no-evidence"?"No evidence":"Extractive answer"));
  container.append(heading);
  if(result.followup)container.append(node("div","followup-note","Continuing the previous topic"));
  if(result.strategy==="aspect-search")container.append(node("div","followup-note","Topic-by-topic document evidence"));
  else if(result.strategy==="question-heading")container.append(node("div","followup-note","Matched document answer section"));
  else if(result.strategy==="comparison-evidence")container.append(node("div","followup-note","Evidence for each compared topic"));
  else if(result.strategy==="extractive-overview")container.append(node("div","followup-note","Extractive document overview"));
  else if(result.retrieval)container.append(node("div","followup-note",result.retrieval==="hybrid"?"Semantic + keyword retrieval":"Evidence-filtered keyword retrieval"));
  const body=node("div","answer"),details=new Map();
  const sources=result.sources||[];
  const sections=node("div","sources");
  if(sources.length)sections.append(node("div","sources-title","RETRIEVED SOURCES"));
  for(const s of sources){
    const detail=node("details","source");
    detail.append(node("summary",null,"["+s.id+"] "+s.name+(s.page?" · Page "+s.page:"")+" · Chunk "+s.ordinal),
      node("p",null,s.text),node("small",null,"Relative retrieval score: "+s.score.toFixed(3)));
    sections.append(detail);details.set(String(s.id),detail);
  }
  for(const part of result.answer.split(/(\[\d+\])/g)){
    const match=part.match(/^\[(\d+)\]$/);
    if(match&&details.has(match[1])){
      const button=node("button","citation",part);button.type="button";button.setAttribute("aria-label","Open source "+match[1]);
      button.onclick=()=>{const d=details.get(match[1]);d.open=true;d.scrollIntoView({behavior:"smooth",block:"nearest"});};body.append(button);
    }else body.append(document.createTextNode(part));
  }
  container.append(body);
  if(result.warning)container.append(node("div","warning",result.warning));
  container.append(sections);
  const actions=node("div","message-actions"),copy=node("button",null,"Copy answer");
  copy.onclick=async()=>{try{await navigator.clipboard.writeText(result.answer);copy.textContent="Copied";}catch{notice("Clipboard unavailable.",true);}};
  actions.append(copy);container.append(actions);
}
$("chat-form").addEventListener("submit",async e=>{
  e.preventDefault();const question=$("question").value.trim();
  if(pending||question.length<2)return;
  if(!selected.size){notice(publicDemo?"Select at least one sample document first.":"Upload and select at least one document first.",true);return;}
  pending=true;scope();notice("");$("welcome")?.remove();
  const user=node("div","message user");user.append(node("div","bubble",question));chat.append(user);
  const assistant=node("div","message");assistant.append(node("div","loading",publicDemo?"Searching sample documents…":"Searching selected documents… First semantic search may take longer while vectors are indexed."));chat.append(assistant);
  $("question").value="";scroll();
  try {
    const requestScope=scopeKey();
    const result=await api("/chat",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({question,document_ids:[...selected],top_k:Number($("top-k").value),
        previous_topic:previousScope===requestScope?previousTopic:null})});
    if(scopeKey()===requestScope){previousTopic=result.topic||null;previousScope=requestScope;}
    addAnswer(assistant,result);
  }catch(error){assistant.replaceChildren(node("div","warning",error.message));$("question").value=question;}
  finally{pending=false;scope();scroll();$("question").focus();}
});
$("question").addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){e.preventDefault();$("chat-form").requestSubmit();}});
(async()=>{
  try{
    const health=await api("/health");publicDemo=!!health.public_demo;
    $("engine").textContent=publicDemo?"Public extractive demo":health.generation==="llm"?"Local / configured LLM":"Local extractive mode";
    $("retrieval").textContent=health.retrieval==="hybrid"?"Hybrid retrieval · "+health.embedding_backend:"Evidence-filtered BM25";
    if(publicDemo){
      $("drop-zone").hidden=true;$("load-demo").hidden=true;$("public-explainer").hidden=false;
      $("public-banner").hidden=false;
      $("reference-link").href="https://github.com/gphbalaji579-hitesh/rag-ai-chatbot";
      $("reference-link").textContent="GitHub repository";
      $("question").placeholder="Ask about the sample documents…";
      $("disclaimer").textContent="Sample excerpts only. Please do not submit personal or confidential information.";
      applyPublicWelcome($("welcome"));bindSuggestions();
    }
    await refresh();
  }catch(e){$("engine").textContent="Server unavailable";notice(e.message,true);scope();}
})();
