const { chromium } = require('playwright');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL}=require('node:url');
const sharp=require('sharp');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN||undefined,args:['--disable-gpu','--disable-dev-shm-usage']});
 try{
 const p=await browser.newPage({viewport:{width:1120,height:1584},deviceScaleFactor:2});
 await p.goto(pathToFileURL(path.resolve('index.html')).href);
 await p.evaluate(()=>document.fonts.ready);
 const checks=await p.evaluate(()=>{
 let out=[];
 for (let s of document.querySelectorAll('svg')) {
 const rects=[];
 for(let el of s.querySelectorAll('text')) {
 let b=el.getBBox();
 let max=Number(el.dataset.max);
 if(b.width>max+1) out.push([el.textContent,'max',Math.round(b.width),max]);
 for(let [r,t] of rects) if (Math.min(b.x+b.width,r.x+r.width)-Math.max(b.x,r.x)>1&&Math.min(b.y+b.height,r.y+r.height)-Math.max(b.y,r.y)>1)out.push(['collision',t,el.textContent]);
 rects.push([b,el.textContent]);
 }
 }
 return out;
 });
 console.log('Text issues:',checks);
 await p.pdf({path:'MOSS-4K-LoRA.pdf',printBackground:true,preferCSSPageSize:true,tagged:true,outline:true});
 await p.addStyleTag({content:'header,details{display:none}main,article{margin:0;padding:0;width:1120px;max-width:none;box-shadow:none}article{display:block}svg{width:1120px;height:1584px}'});
 const ids=await p.locator('article').evaluateAll(els=>els.map(e=>e.id));
 let thumb=[];
 for(let [k,id] of ids.entries()){
   let buf=await p.locator('article svg').nth(k).screenshot({path:id+'.png',animations:'disabled',scale:'device',timeout:12000});
   let preview=await sharp(buf).resize(672,950).png().toBuffer();
   thumb.push({input:preview,left:k%2*686,top:Math.floor(k/2)*964});
 }
 await sharp({create:{width:1358,height:1914,channels:3,background:'#c4d1d1'}}).composite(thumb).png().toFile('contact.png');
 await p.setViewportSize({width:390,height:830});await p.reload();
 console.log('mobile width',await p.evaluate(()=>document.documentElement.scrollWidth));
 await p.locator('summary').first().click();
 console.log('details open',await p.locator('details[open]').count());
 await p.setViewportSize({width:1120,height:1584});await p.goto(pathToFileURL(path.resolve('MOSS-4K-algorithm.svg')).href);await p.evaluate(()=>document.fonts.ready);
 console.log('Poster text issues:',await p.evaluate(()=>Array.from(document.querySelectorAll('text')).filter(t=>t.getBBox().width>+t.dataset.max+1).map(t=>t.textContent)));
 await p.screenshot({path:'MOSS-4K-algorithm.png',scale:'device'});
 } finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
