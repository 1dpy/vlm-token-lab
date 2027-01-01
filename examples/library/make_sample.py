"""Generate an optional 100 s speech/subtitle fixture on Windows, under runs/."""
from pathlib import Path
from fractions import Fraction
import subprocess

import av
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageFont, ImageDraw


def synthesize(p):
    phrases="""周末坐高铁去成都看大熊猫。
请把厨房窗边的花盆移到阳台上。
下个月的摄影比赛已经开始报名了。
我忘了给相机换电池，差点错过这场烟花。
这家面包店的招牌是奶油蛋糕。
我们沿着山间的小路，走到了瀑布旁边。
你有没有看见我昨天买的那把红雨伞？
如果天气晴朗，晚上可以去山顶看星星。
咖啡不用加糖，给我一杯温水就好。"""
    (p/"spoken.txt").write_text(phrases,encoding="utf-8")
    script=r"""
$ErrorActionPreference="Stop"
$tts=New-Object -ComObject SAPI.SpVoice
$voice=@($tts.GetVoices() | Where-Object {$_.GetDescription() -like "*Huihui*"})[0]
if (!$voice) {throw "Microsoft Huihui Desktop is required."}
$tts.Voice=$voice
$lines=Get-Content -LiteralPath "spoken.txt" -Encoding utf8
foreach ($i in 0..8) {
    $tts.Rate=($i%3)-1
    $stream=New-Object -ComObject SAPI.SpFileStream
    $stream.Open((Join-Path (Get-Location).Path "speech$i.wav"),3,$false)
    $tts.AudioOutputStream=$stream
    $null=$tts.Speak($lines[$i])
    $stream.Close()
}
"""
    subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-Command",script],cwd=p,check=True)


def main():
    p=Path("runs/search-fixture")
    p.mkdir(parents=True,exist_ok=False)
    synthesize(p)
    # Independent test cues in the four channels. No ASR test strings in visible text or captions.
    lines="放学以后去球场 飞机即将起飞 绿色的森林步道 记忆里的夏夜 夕阳下的老街 热气球缓缓升起 山谷里的小木屋 远处亮起灯光".split()
    ext="柔软的白色毛毯 周四下午开会 风吹过金色麦田 小船划向湖心 书店在路口右边 照片存进电脑 快递已经送达 冬天的第一场雪".split()
    inside="开往北方的列车 靠窗的位置 讲座即将开始 倒数第二个路口 每个人的童年 青年志愿服务中心 外面的雨停了 清理桌面和书架".split()
    rate=16000
    audio=np.zeros(100*rate,dtype=np.float32)
    for i,f in enumerate([p/f'speech{j}.wav' for j in range(9)]):
        with av.open(str(f)) as a:
            rs=av.AudioResampler(format='flt',layout='mono',rate=rate)
            wave=np.concatenate([b.to_ndarray().ravel() for fr in a.decode(audio=0) for b in rs.resample(fr)])
            pos=rate*(3+11*i)
            audio[pos:pos+len(wave)]=wave
            print('audio',i,pos/rate,len(wave)/rate)
    audio+=np.random.default_rng(321).normal(0,.0015,len(audio)).astype('float32')
    def tm(t):return '00:%02d:%02d,000'%(t//60,t%60)
    def captions(phrases,d):
        return '\n\n'.join(f'{i+1}\n{tm(d+11*i)} --> {tm(d+11*i+3)}\n{t}' for i,t in enumerate(phrases))+'\n'
    (p/'拾景对白练习.srt').write_text(captions(ext,5),encoding="utf-8")
    (p/'embedded.srt').write_text(captions(inside,1),encoding="utf-8")
    font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',32)
    small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
    with av.open(str(p/'base.mp4'),'w') as out:
        v=out.add_stream('libx264',rate=4)
        v.width,v.height,v.pix_fmt=768,432,'yuv420p'
        v.options={'crf':'18','g':'8','preset':'veryfast'}
        a=out.add_stream('aac',rate=rate);a.layout='mono'
        for i in range(100):
            j=i//11
            im=Image.new("RGB",(768,432),['#15244d','#145452','#462c6e','#63432f'][j%4])
            g=ImageDraw.Draw(im);g.text((44,36),'拾景  /  合成语音与字幕     '+str(j+1).zfill(2),font=small)
            g.text((384,200),f'{i//60:02}:{i%60:02}',anchor='mm',font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',68))
            if j<8 and 2<=i%11<6:g.text((384,374),lines[j],font=font,anchor='mm',stroke_width=2,stroke_fill='black')
            for k in range(4):
                fr=av.VideoFrame.from_image(im);fr.pts=i*4+k;fr.time_base=Fraction(1,4);out.mux(v.encode(fr))
            fr=av.AudioFrame.from_ndarray(audio[None,i*rate:(i+1)*rate],format="flt",layout="mono")
            fr.sample_rate=rate;fr.pts=i*rate;fr.time_base=Fraction(1,rate);out.mux(a.encode(fr))
        out.mux(v.encode());out.mux(a.encode())
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-n","-i","base.mp4",
                    "-i","embedded.srt","-map","0:v","-map","0:a","-map","1","-c","copy",
                    "-c:s","mov_text","-movflags","+faststart","拾景对白练习.mp4"],cwd=p,check=True)
    print(p/"拾景对白练习.mp4")


if __name__=="__main__":
    main()
