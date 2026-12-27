const form=document.getElementById("chat-form");
const input=document.getElementById("message");
const messages=document.getElementById("messages");
const welcome=document.getElementById("welcome");
const send=document.getElementById("send");

function addMessage(role,text,meta="",sources=[]){
  welcome.style.display="none";
  const wrap=document.createElement("article");wrap.className=`message ${role}`;
  const avatar=document.createElement("div");avatar.className="avatar";avatar.textContent=role==="user"?"ش":"ز";
  const body=document.createElement("div");body.className="bubble";
  const content=document.createElement("div");content.textContent=text;body.appendChild(content);
  if(meta){const m=document.createElement("div");m.className="meta";m.textContent=meta;body.appendChild(m);}
  if(role==="assistant"&&sources.length){
    const details=document.createElement("details");details.className="sources";
    const summary=document.createElement("summary");summary.textContent=`منابع بازیابی‌شده (${sources.length})`;details.appendChild(summary);
    sources.forEach((s)=>{const item=document.createElement("div");item.className="source";item.textContent=`${s.citation||""} ${s.source_title||s.source_id||"سند بدون عنوان"}${s.section_path? " — "+(Array.isArray(s.section_path)?s.section_path.join(" / "):s.section_path):""}`;details.appendChild(item);});
    body.appendChild(details);
  }
  wrap.append(avatar,body);messages.appendChild(wrap);
  document.getElementById("conversation").scrollTop=document.getElementById("conversation").scrollHeight;
  return wrap;
}
async function postJSON(path,payload){
  const response=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
  const data=await response.json();
  if(!response.ok) throw new Error(data.message||data.detail||"درخواست ناموفق بود.");
  return data;
}
function isEmailDraftIntent(text){
  return /(ایمیل|جیمیل|gmail|email|پیش\s?نویس|draft)/i.test(text);
}
async function createEmailDraft(text,pending){
  let previewData=await postJSON("/api/v1/email-draft",{message:text,confirmed:false});
  for(let attempt=0;attempt<3;attempt++){
    if(!previewData.preview){
      pending.querySelector(".bubble div").textContent=previewData.answer||"پیش‌نمایشی تولید نشد.";
      return;
    }
    pending.querySelector(".bubble div").textContent="پیش‌نویس پیشنهادی:\n\n"+previewData.preview;
    const approved=window.confirm("پیش‌نویس زیر را بررسی کنید. آیا اجازه ساخت همین پیش‌نویس در Gmail را می‌دهید؟\n\n"+previewData.preview);
    if(!approved){
      pending.querySelector(".bubble div").textContent="ساخت پیش‌نویس لغو شد؛ هیچ ایمیلی ساخته یا ارسال نشد.\n\nپیش‌نمایش:\n"+previewData.preview;
      return;
    }
    const result=await postJSON("/api/v1/email-draft",{
      message:text,confirmed:true,approved_preview:previewData.preview,
      confirmation_token:previewData.confirmation_token
    });
    if(result.created){
      pending.querySelector(".bubble div").textContent=result.answer;
      return;
    }
    previewData=result;
  }
  pending.querySelector(".bubble div").textContent="پیش‌نویس در هر بار تولید تغییر کرد؛ برای جلوگیری از ساخت متن تأییدنشده، هیچ Draftی ساخته نشد. دوباره درخواست بده و پیش‌نمایش جدید را بررسی کن.";
}
async function sendMessage(text){
  addMessage("user",text);
  const pending=addMessage("assistant","در حال بررسی درخواست…","",[]);
  pending.querySelector(".bubble div").className="typing";
  send.disabled=true;
  try{
    if(isEmailDraftIntent(text)){
      await createEmailDraft(text,pending);
    }else{
      const data=await postJSON("/api/v1/chat",{message:text});
      pending.querySelector(".bubble div").textContent=data.answer||"پاسخی دریافت نشد.";
      const meta=document.createElement("div");meta.className="meta";
      meta.textContent=`مسیر: ${data.route} · زمان: ${Math.round(data.total_latency_ms||0)} ms · شناسه: ${(data.trace_id||data.request_id||"").slice(0,8)}`;
      pending.querySelector(".bubble").appendChild(meta);
      if(data.retrieved_sources?.length){
        const details=document.createElement("details");details.className="sources";
        const summary=document.createElement("summary");summary.textContent=`منابع بازیابی‌شده (${data.retrieved_sources.length})`;details.appendChild(summary);
        data.retrieved_sources.forEach(s=>{const el=document.createElement("div");el.className="source";el.textContent=`${s.citation||""} ${s.source_title||s.source_id||"سند"}${s.section_path?" — "+(Array.isArray(s.section_path)?s.section_path.join(" / "):s.section_path):""}`;details.appendChild(el);});
        pending.querySelector(".bubble").appendChild(details);
      }
    }
  }catch(err){pending.querySelector(".bubble div").textContent=`خطا: ${err.message}`;}
  finally{send.disabled=false;input.focus();}
}
form.addEventListener("submit",e=>{e.preventDefault();const text=input.value.trim();if(!text)return;input.value="";input.style.height="auto";sendMessage(text);});
input.addEventListener("input",()=>{input.style.height="auto";input.style.height=Math.min(input.scrollHeight,150)+"px";});
input.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    form.requestSubmit();
  }
});
document.querySelectorAll("[data-prompt]").forEach(button=>button.addEventListener("click",()=>{const p=button.dataset.prompt;sendMessage(p);}));
document.getElementById("new-chat").addEventListener("click",()=>{messages.replaceChildren();welcome.style.display="block";input.focus();});
async function checkHealth(){try{const r=await fetch("/health");const d=await r.json();const ok=r.ok&&d.status==="ok";document.getElementById("health-label").textContent=ok?"سرویس آماده است":"سرویس در وضعیت محدود";document.querySelector(".status-dot").classList.toggle("ok",ok);}catch{document.getElementById("health-label").textContent="اتصال به سرویس برقرار نیست";}}
checkHealth();setInterval(checkHealth,30000);
