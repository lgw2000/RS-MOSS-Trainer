/* MOSS 4K measurement report. All figures are original editable SVG diagrams. */
const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict');
process.chdir(__dirname);
const load=n=>JSON.parse(fs.readFileSync('../'+n+'.json','utf8'));
const high=load('comparison').runs, bwd=load('backward').runs, split=load('split_replay'), seven=load('low7'), c=seven.cases, six=load('low6'), g=six.loop_average_s;
const E=Object.fromEntries(split.epochs.map(e=>[e.label,e])), ref=E.epoch_ref13_r0, ep7=E.epoch7_a0, ep6=six.epoch, ep16=E.epoch7_ram16_r0;
const highTime=[high.refhost4,high.tunedraw4,bwd.proj_pick].map(x=>x.mean_seconds);
const fmt=(n,d=3)=>n.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
const pct=(a,b)=>fmt((1-b/a)*100,2)+'%', times=(a,b)=>fmt(a/b,2)+'배';
// Raw JSON preserves its original units. All displayed capacities are MiB.
const fromGiB = n=>n*1024;
const mib = n=>fmt(fromGiB(n),0);
const recordedStep = e=>e.status==='saved' ? e.trainer_metadata_seconds/e.steps : null;
const counters=ep6.counters, calls=counters.situ_direct_forward;
const situInput=counters.situ_input_bytes/calls/2**20;
const situBuffer=counters.situ_storage_bytes/calls/2**20;
const fieldMiB=(bytes)=>fmt(situInput*bytes/256,1);
assert.equal(situInput*208/256,situBuffer);
assert.equal(calls,504);
const stat=(s)=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const W=1120,H=1584, L=64, R=1056, CW=992;
const paper='#fbfcf9', ink='#102b34', sub='#455f68', dim='#536b72', faint='#d4dfdf', green='#006e5b', mint='#74e7c0', pale='#dbf4e8', blue='#2457ab', ice='#e6eefc', white='#ffffff', red='#b53629', warm='#ffdfb1', orange='#944011';
const ko='Noto Sans CJK KR, Noto Sans KR, Malgun Gothic, sans-serif', lat='Lato, Arial, Noto Sans CJK KR, sans-serif', mono='Fira Code, Consolas, monospace';
let parts=[],pages=[];
const add=x=>parts.push(x);
function box(x,y,w,h,fill=ink,r=0,stroke='none',sw=1){
  add(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>`);
}
function line(x,y,xx,yy,col=faint,sw=1.6,dash=''){
 add(`<path d="M${x} ${y} L${xx} ${yy}" fill="none" stroke="${col}" stroke-width="${sw}" stroke-dasharray="${dash||'none'}"/>`);
}
function pathd(d,col,sw=2.6,fill='none',extra=''){ add(`<path d="${d}" stroke="${col}" stroke-width="${sw}" stroke-linejoin="round" stroke-linecap="round" fill="${fill}" ${extra}/>`); }
function dot(x,y,r,fill,stroke='none',sw=0){add(`<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>`)}
function txt(x,y,str,size=23,weight=500,color=ink,anchor='start',max=0,font=ko,spacing=-0.4){
 const avail=max||(anchor==='end'?x-L:anchor==='middle'?Math.min(R-x,x-L)*2:R-x);
 add(`<text x="${x}" y="${y}" fill="${color}" font-family="${font}" font-size="${size}" font-weight="${weight}" text-anchor="${anchor}" letter-spacing="${spacing}" data-max="${avail}" style="font-variant-numeric:tabular-nums">${stat(String(str))}</text>`);
}
const mid=(x,y,t,s,w,c,limit,font)=>txt(x,y,t,s,w,c,'middle',limit,font);
const end=(x,y,t,s,w,c,limit,font)=>txt(x,y,t,s,w,c,'end',limit,font);
const label=(x,y,t,color=green,max=0)=>txt(x,y,t,18,650,color,'start',max,mono,0.45);
function arrow(x1,y1,x2,y2,col=green,w=3.2,head=9){
 let ang=Math.atan2(y2-y1,x2-x1), u=Math.cos(ang),v=Math.sin(ang);
 line(x1,y1,x2-head*u,y2-head*v,col,w);
 pathd(`M${x2} ${y2}l${-head*1.35*u+head*.72*v} ${-head*1.35*v-head*.72*u}l${-1.44*head*v} ${1.44*head*u}Z`,'none',0,col)
}
function top(i,sect,title,subtitle){
 parts=[];box(0,0,W,H,paper);
 for(let j=0;j<4;j++)pathd(`M${L+6+j*12} 47h8l-6 21h-8Z`,'none',0,[ink,ink,green,'#39b694'][j]);
 txt(130,65,'RS    /    MOSS–IMAGE     +     LoRA',19,800,ink,'start',420,lat,1.2);
 end(R,65,`2026.12.17     /     ${sect}     /     0${i}`,18,600,dim,480,mono);
 line(L,89,R,89,ink,2);
 txt(L,169,title,54,900,ink,'start',CW,ko,-2);
 txt(L,221,subtitle,24,500,sub);
 line(L,1515,R,1515,faint,2);
 txt(L,1551,'RTX 4070 Ti SUPER  ·  16,384 MiB     /     3840 × 2160     /     BF16     /     RANK 32',18,750,dim,'start',840,lat,0.55);
 end(R,1551,`0${i}   /   04`,19,600,green,130,mono);
}
function section(y,n,text,right=''){
 label(L,y-1,n);
 txt(L+53,y,text,30,800,ink,'start',690);
 if(right)end(R,y,right,19,550,sub,375);
}
function endPage(name,title,desc){
 const svg=`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${stat(title)}"><title>${stat(title)}</title><desc>${stat(desc)}</desc>\n${parts.join('\n')}\n</svg>`;
 fs.writeFileSync(name+'.svg',svg);
 pages.push({name,title,svg});
}
function table(y,widths,header,rows,{rh=62,hh=52,align=[],light=[],accent=[],size=24,left=L}={}){
 const all=widths.reduce((a,b)=>a+b,0);
 assert.equal(all,CW);
 box(left,y,all,hh,ink,0);
 function row(cells,ty,h,head=false,rowid=-1){
  let x=left;
  cells.forEach((cell,i)=>{
   const a=align[i]||(i?'end':'start'), w=widths[i], pos=a==='end'?x+w-19:a==='middle'?x+w/2:x+19;
   let [s,col,bold,sz]=Array.isArray(cell)?cell:[cell];
   col=col||(head?'#ecf7f5':s==='OOM'?red:s==='미측정'?dim:accent.includes(rowid)?green:ink);
   sz=sz||(head?20:s==='미측정'?20:size);
   const font=/^[0-9.,%×+− /]+$/.test(s)?lat:ko;
   txt(pos,ty+h/2+sz*.353,s,sz,bold||(head?650:s==='미측정'?450:accent.includes(rowid)||s==='OOM'?750:550),col,a,w-31,font);
   x+=w;
  });
 }
 row(header,y,hh,true);y+=hh;
 rows.forEach((cells,j)=>{
  if(light.includes(j))box(left,y,all,rh,pale);
  else if(j%2===1)box(left,y,all,rh,'#f0f4f3');
  row(cells,y,rh,false,j);y+=rh;line(left,y,left+all,y,faint,1.25);
 });
 return y;
}
function note(y,str,color=dim){txt(L,y,str,20,500,color)}
function ring(x,y,n,col=green,r=17){
 dot(x,y,r,col);mid(x,y+6,n,18,800,white,2*r-2,lat);
}
function token(x,y,w,h,name,desc,bg=white,col=ink,stroke=faint){
 box(x,y,w,h,bg,8,stroke,1.8);
 mid(x+w/2,y+h/2-4,name,23,750,col,w-14);
 mid(x+w/2,y+h/2+24,desc,18,500,col===white?'#c6dbdb':sub,w-16);
}
function module(x,y,n,title,subtitle,colour=green){
 ring(x+17,y-8,n,colour);
 txt(x+48,y,title,24,750,ink,'start',430);
 txt(x+48,y+32,subtitle,20,500,sub,'start',440);
}
function bars(x,y,w,vals,colors,he=24,r=3){
 const sum=vals.reduce((a,b)=>a+b,0);
 vals.forEach((v,k)=>{box(x,y,v*w/sum,he,colors[k],r);x+=v*w/sum});
}
function page1(){
 top(1,'BENCHMARK','MOSS 4K LoRA 학습 실측','신규 압축 부스트는 기존 압축 부스트에 SiTU 커널의 압축 입력 직접 읽기를 더했다.');
 box(L,264,CW,195,ink,14);
 txt(92,311,'7,168 MiB 한도   /   OOM 패치 순정 대비 압축 부스트',22,600,'#ccebe4','start',600);
 txt(88,414,times(c.norm.mean_s,c.buf.mean_s),82,900,mint,'start',369);
 line(449,300,449,422,'#426067',1.5);
 txt(485,356,`${fmt(c.norm.mean_s)} → ${fmt(c.buf.mean_s)} 초/스텝`,33,750,white,'start',538);
 txt(485,407,`처리량 기준  ·  스텝 시간 ${pct(c.norm.mean_s,c.buf.mean_s)} 단축`,22,500,'#ccebe4','start',540);
 section(531,'01','다섯 경로의 학습 시간','초/스텝    ·    낮을수록 빠름');
 const [host,raw,zip]=highTime;
 table(560,[316,244,216,216],['학습 경로','13,600 MiB','7,168 MiB','6,144 MiB'],[
 ['순정','OOM','미측정','미측정'],
 ['OOM 패치 순정',fmt(host),fmt(c.norm.mean_s),'미측정'],
 ['기존 부스트',fmt(raw),'OOM','미측정'],
 ['압축 부스트',[fmt(zip),green,850],[fmt(c.buf.mean_s),green,850],fmt(g.reuse)],
 ['신규 압축 부스트','미측정',fmt(c.packet.mean_s),[fmt(g.packet),green,850]]
 ],{rh:60,hh:52});
 note(953,'열은 PyTorch 할당 상한이다. OOM은 메모리 부족으로 중단, 미측정은 실행 기록이 없는 경우다.');
 note(987,'순정은 13,600 MiB에서 첫 스텝 도중 1,014 MiB를 추가 확보하지 못했다.');
 section(1066,'02','각 열에서 비교할 수 있는 범위');
 const rows=[
 ['13,600 MiB','대조군은 블록 입력을 RAM에 뒀다. 선택 압축 추가 시 28.684 초/스텝이다.',`기존 부스트는 ${times(host,raw)}, 압축과 역전파 최적화를 함께 쓰면 ${times(host,zip)}다.`],
 ['7,168 MiB','순정 수식에 활성값 압축과 역전파 분리 등을 더한 대조군이다.',`활성값 RAM 한도는 13,312 MiB다. 신규 압축 부스트는 대조군 대비 ${times(c.norm.mean_s,c.packet.mean_s)}다.`],
 ['6,144 MiB','두 압축 경로 모두 쿼리 기울기를 헤드 4개씩 처리했다.',`SiTU가 압축 입력을 직접 읽으면 스텝 시간이 ${pct(g.reuse,g.packet)} 줄었다. 순정 대조군은 없다.`]];
 rows.forEach(([n,a,b],i)=>{
  const y=1124+104*i;
  line(L,y-30,R,y-30);
  txt(L,y+12,n,23,800,green,'start',191,lat);
  txt(269,y+9,a,22,650,ink,'start',786);
  txt(269,y+44,b,20,500,sub,'start',786);
 });
 box(L,1417,CW,72,'#e8efef',6);
 txt(84,1462,'6,144 MiB는 할당기 상한이다. 카드 전체 사용량은 최대 6,566 MiB로 관측됐다.',21,650,ink,'start',CW-40);
 endPage('01-comparison','MOSS 4K LoRA 학습 실측','다섯 가지 학습 방식의 PyTorch 메모리 한도별 스텝 시간 및 OOM 비교');
}
function page2(){
 top(2,'ACTIVATIONS','역전파를 둘로 나누면 무엇이 줄까?','어텐션과 FFN의 임시값이 동시에 VRAM을 차지하는 시간을 줄인다.');
 section(303,'01','한 블록의 저장과 복원','7,168 MiB  ·  활성값 RAM 13,312 MiB');
 box(L,334,CW,570,'#edf3f2',12);
 label(89,379,'GPU   /   FORWARD');
 end(1032,379,'순전파     ·     왼쪽에서 오른쪽으로',19,600,dim,520);
 const pos=[89,250,495,734,903], wid=[119,204,198,129,128],center=pos.map((x,i)=>x+wid[i]/2);
 const f=['입력 X','어텐션','중간값 M','FFN','출력 Y'];
 const fs=['블록 시작','Q · K · V 계산','잔차 덧셈 후','피드포워드','블록 끝'];
 const bw=['입력 dX','어텐션 역전파','FFN 임시값 해제','FFN 역전파','출력 dY'];
 const bs=['전달','X에서 재개','작업 공간 반환','M에서 재개','기울기'];
 for(let i=0;i<5;i++){
  const hot=i===0||i===2;
  token(pos[i],405,wid[i],89,f[i],fs[i],hot?pale:white,hot?green:ink,hot?'#8ec6b5':faint);
  token(pos[i],736,wid[i],89,bw[i],bs[i],i===2?ice:white,i===2?blue:ink,i===2?'#9eb8dd':faint);
  if(i!==4){
   arrow(pos[i]+wid[i]+6,449,pos[i+1]-6,449,ink,2.8,8);
   arrow(pos[i+1]-6,780,pos[i]+wid[i]+6,780,blue,2.8,8);
  }
 }
 [0,1,2].forEach(i=>arrow(center[i],495,center[i],555,green,3,9));
 txt(698,533,'무손실 압축 후 RAM에 저장',20,700,green,'start',327);
 box(89,557,942,109,ink,8);
 for(const x of [230,476,712])line(x,576,x,647,'#3e5961',1.5);
 [['X','42개'],['어텐션 출력','6개'],['M','42개'],['RAM에 보관','총 90개']].forEach(([title,n],i)=>{
  let x=[156,352,594,870][i];
  mid(x,597,title,20,550,'#d9e5e6',i===0?110:203);
  mid(x,642,n,29,800,mint,i===0?110:203);
 });
 pathd('M150 667 v33 H349',blue,3);line(349,667,349,700,blue,3); arrow(349,700,349,732,blue,3,9);
 pathd('M594 667 v33 H798',blue,3); arrow(798,700,798,732,blue,3,9);
 txt(402,707,'필요할 때 복원',19,700,blue,'start',176);
 label(89,873,'GPU   /   BACKWARD',blue);
 end(1032,873,'역전파     ·     오른쪽에서 왼쪽으로',19,600,dim,520);
 note(947,'42개 블록의 입력과 중간값을 모두 저장했다. 어텐션 출력은 6개만 보관하고 36개는 다시 계산했다.');
 note(982,'FFN 역전파 중에는 Q·K·V를 보관할 필요가 없다. 가중치는 BF16 그대로 전송했다.');
 section(1054,'02','압축으로 분리 지점을 모두 보관','동일한 활성값 묶음의 최대 크기');
 const peak=fromGiB(ep7.activation_raw_peak_GiB), payload=fromGiB(ep7.activation_payload_peak_GiB);
 const start=237,w=625,k=w/peak,p=start+fromGiB(13)*k;
 txt(L,1127,'압축 전',23,650);txt(L,1180,'압축 후',23,650);
 box(start,1102,w,31,'#c1cfd2',4);box(p,1102,w-(p-start),31,'#efae99',3);
 box(start,1155,payload*k,31,green,4);
 line(p,1088,p,1198,ink,2.4,'5 4');
 txt(p+10,1091,'13,312 MiB 한도',17,650,ink,'start',165);
 end(R,1127,fmt(peak,0)+' MiB',24,750,ink,165,lat);
 end(R,1180,fmt(payload,0)+' MiB',24,800,green,165,lat);
 table(1230,[395,294,303],['역전파 처리','압축 끔','압축 켬'],[
 ['한 번에 처리','OOM','OOM'],['어텐션과 FFN 분리','OOM',['6/6 완료 · 저장',green,800]]
 ],{hh:47,rh:55,size:22});
 note(1434,'부스트를 켜고 네 조합을 각각 시험했다. 세 실패는 첫 업데이트 중 FFN을 재계산할 때 발생했다.');
 note(1472,'활성값 RAM을 16,384 MiB로 늘리면 역전파를 분리한 무압축 경로도 완주했다.');
 endPage('02-replay','MOSS 4K · 활성값 압축과 역전파 분리','순전파 중 블록 입력과 FFN 직전 중간값, 일부 어텐션 출력을 무손실 압축한다. 역전파는 FFN이 끝난 다음 어텐션을 처리한다.');
}
function page3(){
 top(3,'KERNELS','6,144 MiB 한도에서 바꾼 두 연산','쿼리 기울기를 계산할 때 쓰는 임시 공간을 줄이고, SiTU가 압축 입력을 직접 읽게 했다.');
 const q=six.dq_scratch,all=q.measured_full_bytes/2**20,group=q.grouped_shape_bytes/2**20;
 section(300,'01','어텐션 역전파  ·  dQ 누산 버퍼','메모리 절약');
 box(L,333,CW,332,'#edf3f2',12);
 txt(91,380,'기존    한 번에 헤드 24개',23,750,ink,'start',553);
 end(1028,380,fmt(all,0)+' MiB',27,800,ink,260,lat);
 for(let j=0;j<24;j++){
   const x=91+39.2*j;
   box(x,402,34.3,49,(Math.floor(j/4)%2)?'#536f7a':'#294c59',3);
   mid(x+17.2,434,j+1,17,700,white,31,lat);
 }
 txt(91,515,'분할    헤드 4개씩 6회',23,750,green,'start',553);
 end(1028,515,fmt(group,1)+' MiB',27,800,green,260,lat);
 for(let j=0;j<4;j++){
    const x=91+39.2*j;
    box(x,537,34.3,49,green,3);mid(x+17.2,569,j+1,18,700,white,31,lat);
 }
 arrow(259,561,328,561,green);
 box(341,537,195,49,pale,6);mid(438,569,'부분합 더하기',21,750,green,176);
 arrow(547,561,619,561,green);
 box(631,537,397,49,pale,6);mid(829,569,'다음 헤드 4개가 같은 버퍼 사용',21,750,green,376);
 pathd('M830 587 v38 H167',green,2.5);arrow(167,625,167,591,green,2.5);
 box(407,607,189,33,'#edf3f2',4);mid(501,631,'6개 그룹 순차 처리',18,700,green,184);
 note(708,'헤드 안에서 더하는 순서를 유지하고 그룹마다 버퍼를 재사용한다. 크기는 버퍼 형상 기준이다.');
 section(788,'02','FFN 활성화 함수  ·  SiTU 직접 읽기','입력 전체를 펼치지 않고 계산');
 const x0=64;
 token(x0,825,243,88,'BF16 행렬곱','LoRA 결과 더하기');
 arrow(315,869,361,869);
 token(371,825,306,88,'hidden · gate','BF16 값 128개씩 묶기',ice,blue,'#a7c0df');
 arrow(686,869,732,869);
 token(742,825,314,88,'무손실 압축','GPU에 압축 입력 보관',pale,green,'#8fc8b7');
 box(64,946,992,237,ink,11);
 arrow(899,913,899,946,green,3,8);
 txt(88,990,'SiTU 순전파 1회 평균  ·  MiB',22,750,white,'start',330);
 end(1030,991,`원본 ${fmt(situInput,1)}    →    확보한 버퍼 ${fmt(situBuffer,1)}`,22,650,mint,585);
 const slots=[[278,'부호·가수 '+fieldMiB(128),'#7ae3c1'],[234,'지수 코드 '+fieldMiB(48),'#b9dafa'],[194,'메타정보 '+fieldMiB(8),'#d9e4e8'],[218,'예외 여유 '+fieldMiB(24),warm]];
 let sx=88;
 slots.forEach(([w,t,co])=>{box(sx,1016,w,51,co,4);mid(sx+w/2,1049,t,20,750,ink,w-10);sx+=6+w});
 txt(88,1111,'지수는 타일 기준값과의 차이를 3비트로 쓴다. 범위를 벗어나면 원래 지수를 따로 저장한다.',20,550,white,'start',946);
 txt(88,1150,'예외 공간은 모든 타일이 공유한다. 부족하면 일반 BF16으로 처리한다. 각 항목은 반올림했다.',20,500,'#c8dcdf','start',943);
 arrow(560,1183,560,1224,green);
 box(L,1224,CW,104,pale,8);
 mid(560,1264,'SiTU 커널 안에서 필요한 비트만 복원 → 조회표에서 함수값과 미분값 읽기',24,800,green,948);
 mid(560,1303,'순전파는 BF16 출력, 역전파는 hidden과 gate의 BF16 기울기를 기록한다.',20,550,ink,935);
 note(1376,'6스텝 저장 실험에서 직접 읽기는 순전파 504회, 역전파 252회였다. 일반 경로로 돌아간 경우는 없었다.');
 note(1415,'행렬곱과 어텐션, AdamW는 기존 정밀도로 계산했다. 압축 입력을 직접 읽는 부분은 SiTU다.');
 txt(L,1475,'두 SiTU 경로 모두 할당 피크는 5,966 MiB였다. 피크를 낮춘 변경은 dQ 분할이다.',23,750,green);
 endPage('03-kernels','MOSS 4K · dQ 분할과 SiTU 직접 읽기','헤드 24개를 4개씩 처리하며 임시 누산 버퍼를 공유한다. 타일 하나에 든 128개 값의 비트를 무손실로 보관하고 SiTU 내부에서 복원한다.');
}
function page4(){
 top(4,'VALIDATION','가장 큰 차이는 어텐션 역전파에서 났다','7,168 MiB 상한에서 어텐션 역전파를 바꾸자 62.760 → 33.425 초/스텝으로 줄었다.');
 section(299,'01','부스트를 단계별로 켠 결과','7,168 MiB    ·    초/스텝');
 const series=[['순정 수식 + 저메모리 패치',c.norm,'#607983'],['기본 부스트',c.native,'#607983'],['+ 어텐션 역전파 최적화',c.full,blue],['+ FFN 버퍼 재사용',c.buf,green],['+ SiTU 압축 직접 읽기',c.packet,green]];
 const x=360,w=524;
 series.forEach(([key,row,col],i)=>{
   const y=359+i*57;
   txt(L,y,key,21,700,col===green?green:ink,'start',285);
   box(x,y-22,w,25,'#e3e9e8',3);box(x,y-22,row.mean_s/c.norm.mean_s*w,25,col,3);
   end(R,y+1,fmt(row.mean_s),26,800,col,154,lat);
 });
 note(641,`역전파 최적화 전후의 차이는 ${fmt(c.native.mean_s-c.full.mean_s)} 초/스텝이다. 전체 학습 루프를 측정했다.`);
 note(676,'모든 행에 활성값 압축과 역전파 분리를 적용했다. 마지막 행에서만 GPU의 SiTU 입력도 압축했다.');
 section(754,'02','SiTU 입력만 바꿨을 때','초/스텝    ·    같은 행에서 비교');
 const sign=(a,b)=>(b>a?'+':'−')+fmt(Math.abs(100*(b/a-1)),2)+'%';
 table(783,[335,213,230,214],['한도 · dQ 동시 처리','일반 입력','압축 입력','시간 변화'],[
 ['7,168 MiB  ·  헤드 24개',fmt(c.buf.mean_s),fmt(c.packet.mean_s),[sign(c.buf.mean_s,c.packet.mean_s),orange,750]],
 ['6,144 MiB  ·  헤드 4개',fmt(g.reuse),fmt(g.packet),[sign(g.reuse,g.packet),green,800]]
 ],{rh:54,hh:49,size:22});
 note(983,'6,144 MiB에서는 순서를 바꿔 두 번 비교했다. 한도에 따라 헤드 수도 달라 두 행을 직접 비교할 수 없다.');
 section(1054,'03','6스텝 학습 후 저장한 LoRA','6스텝 평균    ·    첫 스텝 포함');
 table(1081,[316,170,166,162,178],['학습 경로 · 한도','할당 MiB','카드 MiB','RSS MiB','초/스텝'],
 [[ref,'무압축 부스트  ·  13,600 MiB'],[ep7,'분리 + 압축  ·  7,168 MiB'],[ep6,'신규 압축  ·  6,144 MiB']].map(([e,name])=>[
 [name,ink,600,20],fmt(e.torch_allocated_peak_MiB,0),fmt(e.nvidia_smi_device_sampled_peak_MiB,0),mib(e.process_rss_high_water_GiB),fmt(recordedStep(e))
 ]),{rh:50,hh:48,light:[2],size:22});
 note(1321,'할당은 PyTorch, 카드는 GPU 전체, RSS는 학습 프로세스 RAM의 최대 관측값이다.');
 note(1357,'단기 14건의 매개변수 504개, 저메모리 저장본 2개의 텐서 756개가 기준과 비트 단위로 일치했다.');
 line(L,1390,R,1390);
 txt(L,1430,'MOSS-Image Base  ·  sd-scripts v0.12.2  ·  AdamW  ·  Rank / Alpha 32  ·  배치 1  ·  시드 42',19,600,ink);
 txt(L,1466,'타일 VAE·텍스트 캐시는 공통이다. 단기 측정은 예열 후 2스텝 평균이며 장기 학습은 검증하지 않았다.',19,500,sub);
 endPage('04-validation','MOSS 4K · 단계별 속도와 저장 검증','어텐션 역전파와 FFN 최적화의 차이를 분리했다. 신규 압축 SiTU는 6,144 MiB에서는 3.47% 빨랐고 7,168 MiB에서는 0.43% 느렸다.');
}
page1();page2();page3();page4();
const pageNames=['실측 비교','역전파 분리','dQ와 SiTU','검증 결과'];
const details=[
 ['속도 비교 기준', '순정은 타일 캐시를 사용한 tiledstock4다. 13,600 MiB에서 FFN을 실행하던 중 첫 업데이트를 마치지 못했다. 할당 한도를 해제한 순정의 성능은 측정하지 않았다.',
 '13,600 MiB 대조군은 블록 입력만 RAM에 옮겼다. 부스트 경로의 활성값 RAM 예산은 10,240 MiB다. 무압축은 어텐션 출력 32개를 보관했고 선택 압축은 42개를 모두 보관했다. 별도 역전파 비교에서는 같은 압축 설정의 기본 역전파가 '+fmt(bwd.proj_ref.mean_seconds)+' 초/스텝, 자동 선택한 wide 역전파가 '+fmt(bwd.proj_pick.mean_seconds)+' 초/스텝이었다.',
 '7,168 MiB 대조군은 순정 수식을 유지하고 압축 전송, 역전파 분리, RMSNorm 재계산, SiTU 분할, LoRA 버퍼 재사용을 적용했다. 표에서 기존 부스트는 활성값 무압축·역전파 일괄 처리로 OOM이 났다. 4쪽 기본 부스트는 저메모리 패치를 사용한 별도 실험이다.'],
 ['블록의 어느 지점에서 나눴나?', '어텐션 출력을 입력에 더한 직후의 M을 보관한다. FFN을 끝낸 후 들어오는 기울기로 FFN만 재계산하고 역전파한다. 임시값을 반환한 다음 원래 블록 입력 X를 불러 어텐션을 처리한다.',
 '스텝당 42개 블록의 X와 M, 어텐션 출력 6개까지 총 90개를 압축해 RAM에 저장한다. 저장한 활성값의 최대 크기가 '+mib(ep7.activation_raw_peak_GiB)+' MiB에서 '+mib(ep7.activation_payload_peak_GiB)+' MiB로 '+pct(ep7.activation_raw_peak_GiB,ep7.activation_payload_peak_GiB)+' 감소했다. 이는 같은 텐서들을 압축 전후로 센 값이다. 무압축 실패 실행에서 이 크기만큼 할당했다는 뜻은 아니다.',
 '활성값 RAM은 프로세스 RAM의 일부다. 가중치 전송은 무압축이고, QKV 투영값을 별도로 저장하는 경로는 껐다.'],
 ['무손실 압축을 푸는 위치', '타일 하나에는 BF16 값 128개가 들어간다. 부호와 가수는 원래 비트대로 보관하며 지수 기준값은 최대 지수에서 6을 뺀 값과 0 중 큰 쪽이다. 차이 0~6은 3비트로 쓴다. 코드 7은 예외이므로 별도 영역의 원래 지수를 쓴다.',
 'SiTU는 hidden과 gate의 비트를 커널 내부에서 복원해 조회표의 인덱스로 쓴다. 순전파 '+fmt(calls,0)+'회 기준으로 호출당 평균 고정 영역은 '+fieldMiB(184)+' MiB이며 예외용으로 '+fieldMiB(24)+' MiB를 추가 확보한다. 각 항목은 개별 반올림했다. 버퍼 절감률은 18.75%다. 압축 시점에는 원본과 버퍼가 함께 존재한다.',
 'dQ는 어텐션 쿼리의 기울기다. FP32 부분합을 헤드 4개씩 합친 다음 같은 CUDA 스트림에서 다음 그룹이 임시 공간을 덮어쓴다.'],
 ['측정과 검증 범위', 'RTX 4070 Ti SUPER (공칭 16,384 MiB), PyTorch 2.14.0+cu130, Triton 3.8.0, 결정론 활성화. 고정 학습률 0.0001, 전송 블록 40개. 같은 배경 두 장과 타일 크기 1,280px, 겹침 192px의 캐시를 사용했다.',
 '13,600 MiB에서 첫 스텝의 자동 선택 비용을 포함한 3스텝 평균은 기본 역전파 '+fmt(bwd.proj_ref.first_plus_loop_seconds/3)+' 초/스텝, 최적화 역전파 '+fmt(bwd.proj_pick.first_plus_loop_seconds/3)+' 초/스텝이다. 단기 속도표는 실행별 첫 스텝을 제외한 다음 2스텝 루프 평균이다. 모델 적재, 캐시 생성과 최종 저장은 제외했다. 7,168 MiB 단계 비교의 기본 어텐션 역전파만 작업 공간 추정 계수가 36이며 나머지는 22다. 보관 수와 전송량은 같았다. 6,144 MiB는 압축 → 일반 → 일반 → 압축 순으로 측정했다.',
 '저장 실험은 이미지 2장씩 3회 반복한 6스텝으로, 초/스텝은 학습기 메타데이터의 시작과 종료 시각 차이를 6으로 나눈 값이다. 카드 사용량은 초당 4회 관측했고 메모리 표는 MiB 단위로 반올림했다. 무압축 기준과 비교한 값은 텐서 이름, 자료형, 형상과 원시 바이트다. 파일 메타데이터, 장기 학습, 물리 메모리 6,144 MiB인 카드의 검증은 포함하지 않았다.']
];
const style=`
*{box-sizing:border-box}body{background:#dbe4e4;color:#102b34;margin:0;font:16px/1.7 "Noto Sans CJK KR","Malgun Gothic",sans-serif;word-break:keep-all}header{position:sticky;top:0;z-index:5;background:#102b34;color:#fff}
nav{max-width:934px;margin:auto;padding:10px 8px;display:flex;gap:4px;align-items:center;justify-content:space-between}
nav a,button{font:inherit;font-size:14px;color:white;border:0;cursor:pointer;text-decoration:none;font-weight:650;background:none;white-space:nowrap;padding:6px 12px;border-radius:6px}
nav a:hover,nav a[aria-current],button:hover{color:#74e7c0;background:#26454e}
main{margin:auto;max-width:934px;padding:0 10px 40px}
article{margin:24px auto 38px;scroll-margin-top:78px;box-shadow:0 3px 14px #18333416;background:#fbfcf9}
svg{display:block;width:100%;height:auto}
details{background:#f2f7f5;padding:14px 24px;border-top:1px solid #d4dfdf}
summary{cursor:pointer;font-weight:750;color:#006e5b}button{color:#74e7c0}nav a:focus-visible,button:focus-visible{outline:2px solid #74e7c0}
@media(max-width:680px){nav{overflow:auto}nav a,button{font-size:13px;padding:5px 8px}main{padding:0 0 1px}article{margin:12px 0}details{font-size:14px;padding:14px 18px}}
@page{size:210mm 297mm;margin:0}
@media print{body,main,article,svg{margin:0;padding:0;max-width:none;width:210mm;background:white;box-shadow:none}header,details{display:none}article,svg{height:297mm}article{break-inside:avoid;break-after:page}article:last-child{break-after:auto}*{print-color-adjust:exact;-webkit-print-color-adjust:exact}}`;
const html=`<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MOSS 4K LoRA | 메모리 한도별 학습 실측</title><style>${style}</style>
<header><nav>${pages.map(({name},i)=>`<a href="#${name}">${i+1}  ${pageNames[i]}</a>`).join('')}<button onclick="window.print()">PDF 인쇄</button></nav></header>
<main>${pages.map(({name,title,svg},i)=>`<article id="${name}" aria-label="${title}">${svg}<details><summary>${details[i][0]}</summary>${details[i].slice(1).map(t=>`<p>${stat(t)}</p>`).join('')}</details></article>`).join('')}</main>
<script>let obs=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting)document.querySelectorAll("nav a").forEach(a=>a.toggleAttribute("aria-current",a.hash==="#"+e.target.id))}),{rootMargin:"-18% 0px -60% 0px"}); document.querySelectorAll("article").forEach(el=>obs.observe(el));</script></html>`;
fs.writeFileSync('index.html',html);
const dataRows=[['분류','실행 ID','PyTorch 상한 MiB','학습 경로','단기 평균 초/스텝','저장 실험 완료 스텝 수','저장 실험 평균 초/스텝 (첫 스텝 포함)','PyTorch 할당 피크 MiB','카드 관측 피크 MiB','최대 RSS MiB','비고']];
dataRows.push(['OOM','tiledstock4',13600,'순정','','','','','','','첫 업데이트 FFN에서 1014 MiB 추가 할당 실패']);
function runrow(tag,cap,label,sec,peak,desc=''){dataRows.push(['단기',tag,cap,label,sec,'','',peak,'','',desc])}
for(let [tag,name] of [['refhost4','OOM 패치 순정'],['tunedraw4','기존 부스트'],['selective4','선택 압축 · 기본 역전파'],['proj_ref','선택 압축 · 역전파 비교 기준'],['proj_pick','압축 부스트 · wide 역전파']]){
 const d=load('results/'+tag);
 runrow(tag,13600,name,d.mean,d.peak_MiB,tag==='refhost4'?'블록 입력을 RAM에 보관':'활성값 RAM 10,240 MiB')
}
for(let [i,r] of Object.values(c).entries())runrow(r.run,7168, ['OOM 패치 순정','기본 부스트 + 저메모리 패치','어텐션 역전파 최적화','압축 부스트','신규 압축 부스트'][i],r.mean_s,r.peak_MiB,'활성값 RAM 13,312 MiB');
for(let r of six.runs)runrow(r.run,6144,r.mode==='reuse'?'압축 부스트':'신규 압축 부스트',r.mean_s,r.peak_MiB,'활성값 RAM 13,312 MiB · 헤드 4개씩');
for(let e of [...split.epochs,ep6])dataRows.push([e.status==='saved'?'저장':'OOM',e.label,e.limit_MiB,(e.split_requested?'분리':'일괄')+' · '+(e.route==='r'?'무압축':e===ep6?'압축 + SiTU 직접 읽기':'압축'),'',e.steps??e.updates,recordedStep(e),e.torch_allocated_peak_MiB,e.nvidia_smi_device_sampled_peak_MiB,e.process_rss_high_water_GiB==null?'':fromGiB(e.process_rss_high_water_GiB),'활성값 RAM '+mib(e.host_budget_GiB)+' MiB']);
fs.writeFileSync('measurements.csv','\ufeff'+dataRows.map(row=>row.map(v=>'"'+String(v??'').replaceAll('"','""')+'"').join(',')).join('\r\n')+'\r\n');
console.log(pages.map(p=>p.name));
// A standalone graphic with the three separate experiments, drawn from the same run data.
function overview(){
 top(0,'ALGORITHM','MOSS 4K 학습, 메모리를 줄인 방법','순전파에서 무엇을 남기고 역전파에서 언제 복원하는지가 핵심이다.');
 parts=parts.map(v=>v.replace('ALGORITHM     /     00','METHODS').replace('00   /   04','MOSS   /   4K'));
 section(300,'01','어텐션 출력을 남겨 재계산을 줄인다','PyTorch 한도 13,600 MiB');
 const row=(y,title,n,sec,c)=>{
   txt(L,y+22,title,22,750,c,'start',210);
   for(let i=0;i<42;i++)box(282+i*12.5,y,9.8,28,i<n?c:'#cbd7d8',1);
   end(898,y+22,n+'/42',20,800,c,90,lat);
   end(R,y+22,fmt(sec)+' 초/스텝',19,800,ink,151);
 };
 box(L,328,CW,67,'#edf3f2',6);
 txt(84,371,'순정',22,750,ink,'start',94);
 arrow(171,363,207,363,ink);
 txt(229,371,'첫 스텝 OOM',22,750,red,'start',160);
 arrow(392,363,455,363,ink);
 txt(480,371,'블록 입력을 RAM에 보관',22,700,ink,'start',294);
 arrow(767,363,824,363,ink);
 end(1037,371,fmt(highTime[0])+' 초/스텝',22,800,ink,204);
 row(431,'기존 부스트',32,highTime[1],blue);
 row(490,'+ 무손실 압축',42,high.selective4.mean_seconds,green);
 note(565,'한 칸은 블록 하나다. 활성값 RAM 10,240 MiB에 보관한 출력은 색으로, 재계산한 출력은 회색으로 표시했다.');
 txt(L,607,'활성값 압축 + 어텐션 역전파 최적화',22,700,ink,'start',600);
 end(R,607,fmt(highTime[2])+' 초/스텝',25,850,green,326);
 line(L,639,R,639);
 section(697,'02','역전파를 둘로 나눠 작업 공간을 비운다','7,168 MiB  ·  활성값 RAM 13,312 MiB');
 token(64,735,176,82,'입력 X','블록 시작',pale,green);
 token(282,735,204,82,'어텐션','Q · K · V 계산');
 token(531,735,247,82,'중간값 M','어텐션을 더한 결과',pale,green);
 token(824,735,232,82,'FFN','피드포워드');
 [[245,277],[491,526],[784,819]].forEach(([a,b])=>arrow(a,776,b,776,ink,3,8));
 [152,384,654].forEach(x=>arrow(x,818,x,852,green,3,8));
 box(L,854,CW,83,ink,7);
 txt(87,907,'RAM',21,850,mint,'start',90);
 txt(194,907,'입력 42개  +  어텐션 출력 6개  +  중간값 42개',22,650,white,'start',527);
 end(1031,907,mib(ep7.activation_raw_peak_GiB)+' → '+mib(ep7.activation_payload_peak_GiB)+' MiB',24,800,mint,292);
 pathd('M152 938v21h54 M384 938v21H206',blue,3);arrow(206,959,206,983,blue);
 pathd('M654 938v21h259',blue,3);arrow(913,959,913,983,blue);
 token(64,986,284,86,'어텐션 역전파','X에서 다시 계산',ice,blue);
 token(420,986,280,86,'FFN 임시값 해제','VRAM 반환');
 token(772,986,284,86,'FFN 역전파','M을 복원해서 시작',ice,blue);
 arrow(765,1029,707,1029,blue);arrow(413,1029,355,1029,blue);
 note(1116,'역전파는 오른쪽부터 진행한다. 네 조합 중 압축과 분리를 함께 켠 경우에만 6스텝을 마치고 LoRA를 저장했다.');
 line(L,1148,R,1148);
 section(1206,'03','dQ는 헤드별로, SiTU는 타일별로 처리','6,144 MiB  ·  활성값 RAM 13,312 MiB');
 const lo=[[L,green,pale,'dQ  /  임시 버퍼','헤드 24개 → 4개씩 6회','1,143 → 190.5 MiB'],[571,blue,ice,'SiTU  /  스텝 시간','BF16 입력 → 커널 안에서 압축 입력 복원',fmt(g.reuse)+' → '+fmt(g.packet)+' 초/스텝']];
 for(const [x,col,bg,k,a,v] of lo){
  box(x,1240,485,167,bg,9);
  txt(x+23,1281,k,20,800,col,'start',442);
  txt(x+23,1323,a,21,650,ink,'start',442);
  txt(x+23,1379,v,32,850,col,'start',442);
 }
 note(1451,'dQ는 쿼리 기울기다. SiTU 비교 양쪽 모두 헤드를 나눴다. 학습 루프는 예열 1회 후 2스텝을 측정했다.');
 note(1486,'6,144 MiB는 PyTorch 상한이다. 최대 할당량은 5,966 MiB, 카드 전체 관측 피크는 6,566 MiB였다.');
 endPage('MOSS-4K-algorithm','MOSS 4K LoRA 학습 알고리즘','어텐션 출력 보관, 역전파 분리, dQ 버퍼 공유와 SiTU 커널 내부 복원 과정을 세 조건별로 비교한다.');
}
overview();
