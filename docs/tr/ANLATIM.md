# street-scene-analyzer: Türkçe anlatım

Bu dosya senin için: projeyi bir mülakatta kendi cümlelerinle anlatabilmen için yazıldı.
Buradaki bütün sayılar `reports/` klasöründeki dosyalardan alındı. Ezberlemeden önce
`reports/RESULTS.md` dosyasına bir bak; sayılar yeniden üretilirse o dosya günceldir.

## 30 saniyelik anlatım

"Sokak fotoğraflarını analiz eden bir araç yaptım, ama önce gizlilik geliyor. Fotoğraf
sisteme girince ilk iş yüzler ve plakalar bulanıklaştırılıyor. Ondan sonra araç sayıyor,
gökyüzü ve yeşil alan oranını tahmin ediyor, tabelaları okuyor. Çıktı, bulanıklaştırılmış
bir görüntü ve bir JSON 'sahne kartı'. Komut satırından da, web servisi olarak da çalışıyor.
Her sayının yanında 'gerçekte şu aralıkta' bilgisi de var.
Yüzlerin yüzde 92,5'ini kapatıyor; bunu bir hukuki garanti olarak değil, en iyi çaba olarak
sunuyorum ve nerede zayıf olduğunu da ölçtüm."

## 2 dakikalık anlatım

"Proje bir üniversite dersinde başladı, sonra sıfırdan bağımsız bir araç olarak yeniden
kurdum. Fikir şu: sokak fotoğrafı faydalı veri ama içinde insanların yüzü ve araç plakası
var, yani kişisel veri. Çoğu analiz kodu ham fotoğrafı okur, bulanıklaştırmayı en sona
bırakır. Ben sırayı tersine çevirdim ve kodla zorunlu kıldım.

Altı aşama var: iyileştirme, anonimleştirme, sayma, sahne bileşimi, tabela okuma ve kart.
İyileştirme koşullu: fotoğraf karanlıksa ya da sisliyse düzeltiyor, iyiyse dokunmuyor.
Anonimleştirme yüz dedektörünü bilerek düşük eşikle çalıştırıyor, çünkü gizlilikte bir ağacı
yanlışlıkla bulanıklaştırmak, bir yüzü kaçırmaktan daha ucuz. Yüzü bulunamayan insanın baş
bölgesini, her aracın da alt kısmını kapatıyor.

Ölçtüğüm sonuçlar: Open Images'taki 816 yüzün yüzde 92,5'i, katı modda yüzde 96,6'si
kapanıyor. Plakaların yüzde 96,8'si kapanıyor ama bunu aracın alt yarısını komple
bulanıklaştırarak yapıyorum, yani kaba bir yöntem. Saymada ilk sürüm
kalabalıkta zorlanıyordu: on ve üstü kişide ortalama 2,7 kişi şaşıyordu. Daha büyük bir dedektöre
geçip her sınıfa ayrı eşik seçince 2,2'ye indi. Tam sayı hâlâ zor, o yüzden kart artık '7 kişi,
muhtemelen 6 ile 11 arası' diyor; bu aralıklar test fotoğraflarının yüzde 86'sında doğru çıktı. Türkçe
tabela okumada karakter hata oranı 0,114, ama bu çizdirdiğim sentetik tabelalarda.

Lisans konusuna dikkat ettim: depo MIT, o yüzden AGPL lisanslı YOLO kullanmadım; YOLOX,
YuNet ve Tesseract kullandım. Depoda tanınabilir insan ya da okunabilir plaka içeren tek bir
fotoğraf yok."

## 5 dakikalık anlatım

**1. Problem (30 sn).** "Bir belediye ya da bir araştırmacı sokak fotoğraflarından bilgi
çıkarmak ister: kaç araç var, tabela ne diyor, ne kadar yeşil görünüyor. Ama bu fotoğraflar
KVKK ve GDPR açısından kişisel veri. Benim sorum şuydu: analizi, ham görüntü hiçbir yere
yazılmadan ve hiçbir sonraki adım ham pikseli görmeden yapabilir miyim?"

**2. Mimari (1 dk).** "Altı aşamalı bir boru hattı kurdum. Her aşama aynı arayüze sahip bir
sınıf: `run(ctx)`. Aşamalar otomatik olarak süre ölçüyor ve YAML dosyasından açılıp
kapatılabiliyor. Anonimleştirme ikinci aşama; ondan sonraki her aşama sadece
bulanıklaştırılmış pikseli görüyor. Bunu söz olarak bırakmadım: anonimleştirme kapalıyken
boru hattı kurulmayı reddediyor, yazma fonksiyonu anonimleştirmeden geçmemiş bir sonucu
diske yazmayı reddediyor. Web servisinde yüklenen dosya sadece bellekte işleniyor."

**3. Anonimleştirme (1 dk).** "Yüz için YuNet kullanıyorum. Tek geçişte ve standart
eşiğinde yüzlerin sadece yüzde 52'sini kapatıyordu. Eşiği 0,3'e indirdim, görüntüyü
örtüşen karolara bölüp her karoda tekrar aradım ve yüzü bulunamayan insanlar için baş
bandı ekledim: yüzde 92,5'e çıktı. Katı modda yüzü emin olmayan insanın tamamı
kapatılıyor: yüzde 96,6, ama görüntünün yüzde 28'i bulanıyor. Plaka için klasik görüntü
işlemeyle bir plaka bulucu yazdım, sadece yüzde 34 kapattı. Onu varsayılandan çıkardım ve
aracın alt bandını kapatan kaba ama güvenilir yönteme geçtim."

**4. Analiz kısmı (1 dk).** "Saymayı YOLOX-l ile yapıyorum; kutuları anonimleştirme
aşamasında zaten bulduğum için dedektör tek kez çalışıyor. Her sınıfın eşiğini verinin bir
yarısında seçtim, sonucu diğer yarıdaki 476 fotoğrafta raporladım: tam isabet yüzde 47, artı eksi bir
içinde yüzde 83. Aynı fotoğraflarda ilk sürüm yüzde 41 idi. Asıl yenilik aralık: 'dedektör 7 kişi
dediğinde gerçekte kaç kişi vardı' sorusunu 476 fotoğrafta sayıp 10 fotoğrafın 8'ini kapsayan aralığı
çıkardım, sonra hiç görmediği yarıda denedim: yüzde 86 tuttu. Kalabalığa yakınlaşıp parça parça
saymayı da denedim; beş kat işe karşılık hata 0,80'den 0,79'a indi, bıraktım. Sahne bileşimi için izinli lisanslı bir segmentasyon modeli
bulamadım, bu yüzden renk ve konuma dayalı bir sezgisel yöntem yazdım ve her çıktıda
'bu segmentasyon değil' diye etiketledim. Tabela okumada Tesseract'ın Türkçe modelini
kullanıyorum; sadece İngilizce modelle Türkçe harflerin yüzde sıfırı doğru çıkıyor, Türkçe
modelle yüzde 86'sı."

**5. Dürüstlük ve sonraki adım (1 dk).** "En zayıf yerleri biliyorum: 24 pikselden küçük
yüzlerde kapama yüzde 82 ve elimde sadece 44 örnek var. OCR sayıları gerçek fotoğraftan
değil. Dersteki iki modülü bilerek çıkardım: yerel öznitelik eşleştirmeyle yapı tanıma
işe yaramadı, mevsim değiştiren GAN ise ölçüm değil resim üretiyordu. Sıradaki işler:
WIDER FACE üzerinde küçük yüz testi, eğitilmiş bir plaka dedektörü ve gerçek Türkçe tabela
fotoğraflarıyla OCR testi."

## Parçalar: ne yapıyor, neden öyle

| Parça | Ne yapıyor | Neden böyle |
|---|---|---|
| `stages/enhance.py`, `enhance_ops.py` | Fotoğrafı ölçer (parlaklık, kontrast, sis, gürültü, renk kayması) ve sadece bozuk olanı düzeltir | Her fotoğrafa bütün filtreleri uygulamak iyi fotoğrafı bozuyor: temiz fotoğrafta SSIM 0,74'ye düşüyor. Koşullu sürüm 40 temiz fotoğrafın 30'una hiç dokunmadı |
| `stages/anonymise.py`, `redact.py` | Yüz, baş bandı, katı modda bütün insan, araçların alt bandı | Önce gizlilik. Karanlık fotoğrafta yüz bulunamaz, o yüzden iyileştirme bundan önce gelir |
| `detectors/yunet.py` | Yüz dedektörü; tam görüntü + örtüşen karolar | Küçük yüzler tam görüntüde kaybolur, karoda büyür |
| `detectors/yolox.py` | İnsan, araç, trafik ışığı vb. kutuları | Apache-2.0 lisanslı; Ultralytics YOLO AGPL olduğu için kullanılmadı |
| `stages/count.py`, `count_ranges.py` | Sınıf başına nesne sayısı ve gerçek sayının muhtemel aralığı | Anonimleştirmede bulunan kutuları yeniden kullanır, dedektör bir kez çalışır. Tek sayı yanıltıcı olabilir; aralık ne kadar şaşabileceğini söyler |
| `compose_heuristic.py` | Gökyüzü ve bitki örtüsü oranı | Segmentasyon değil, renk kuralı. Açıkça etiketli |
| `ocr_engine.py`, `textnorm.py` | Tabela metni, Türkçe büyük/küçük harf kuralları | Araç kutularının içindeki metin atılır, böylece plaka metni karta giremez |
| `stages/card.py` | JSON sahne kartı + kutuları çizilmiş görüntü | Kartta piksel ya da yüz kesiti yok, sadece kutu, sayı, metin |
| `cli.py` | `street-scene analyze / anonymize / benchmark` | Toplu çalıştırma ve aşama başına süre |
| `api.py`, `app/` | FastAPI: `/health`, `/analyze`, `/samples` ve web sayfası (sayılar yol tabelası gibi görünür, tıklayınca nesneler fotoğrafta işaretlenir) | Görüntü ham gövde olarak alınır; çok parçalı (multipart) yükleme diske geçici dosya yazabildiği için kabul edilmez |
| `synth.py` | Çizilmiş sokak sahneleri ve tabelalar | Testlerde gerçek insan fotoğrafı kullanmamak için; "yüz" yerine rastgele dokulu kareler var |
| `tests/` | 143 test | Model dosyası ve internet olmadan çalışır; sahte dedektörler doğru cevabı döndürür |

Küçük örnek: sahnede sırtı dönük bir yaya var. Yüz dedektörü hiçbir şey bulmaz. YOLOX
"insan" kutusu verir. Kutunun üst yarısında yüz olmadığı için kutunun üst yüzde 22'si
(baş bandı) bulanıklaştırılır. Katı modda kutunun tamamı bulanıklaştırılır.

## Sözlük

- **Anonimleştirme / redaksiyon**: Görüntüde kişiyi tanıtabilecek bölgeyi geri
  döndürülemeyecek şekilde bozmak. Burada mozaik + yumuşatma ya da düz renk dolgu.
- **Yüz tespiti (detection)**: "Burada bir yüz var" demek. **Yüz tanıma (recognition)**:
  "Bu yüz şu kişiye ait" demek. Bu projede sadece tespit var, tanıma yok.
- **Recall (duyarlılık)**: Gerçekte var olan yüzlerin yüzde kaçını yakaladım. Gizlilikte
  önemli olan bu.
- **Precision (kesinlik)**: Yüz dediklerimin yüzde kaçı gerçekten yüz. Burada bilerek feda
  edildi.
- **Eşik (threshold)**: Dedektörün güven puanı bu değerin üstündeyse kabul et. Düşük eşik:
  daha çok yakalama, daha çok yanlış alarm.
- **Kapsama (coverage)**: Etiketli kutunun yüzde kaçı bulanıklaştırıldı. Yüzde 80 ve üstü
  "kapatıldı" sayılıyor.
- **Karo (tile)**: Görüntüyü örtüşen parçalara bölüp her parçada ayrı arama yapmak.
- **NMS (non-maximum suppression)**: Aynı nesne için üst üste binen kutulardan en iyisini
  tutmak.
- **ONNX / ONNX Runtime**: Modeli çerçeveden bağımsız saklama biçimi ve onu CPU'da
  çalıştıran kütüphane. PyTorch kurmaya gerek kalmıyor.
- **YOLOX**: Megvii'nin nesne dedektörü, Apache-2.0. **YuNet**: küçük ve hızlı yüz
  dedektörü, BSD-3-Clause. **Tesseract**: açık kaynak OCR motoru, Apache-2.0.
- **AGPL**: Kullanan projeyi de aynı lisansla açmaya zorlayan lisans. MIT bir depoyla
  uyuşmaz.
- **PSNR**: İki görüntü arasındaki piksel farkının desibel cinsinden ölçüsü; yüksek iyi.
- **SSIM**: Yapısal benzerlik, 0 ile 1 arası; 1 aynı görüntü demek.
- **Sentetik bozulma**: Temiz fotoğrafı bilinen miktarda karartmak, sislemek, gürültü
  eklemek. Böylece "doğrusu" elimizde olur ve iyileştirmeyi ölçebiliriz.
- **CLAHE**: Bölgesel kontrast artırma. **Gamma**: parlaklık eğrisi düzeltmesi.
  **Dehaze**: karanlık kanal yöntemiyle sis giderme.
- **OCR**: Görüntüden metin okuma. **CER**: karakter hata oranı; 0,114 demek yaklaşık her
  9 karakterden biri hatalı. **Kelime doğruluğu**: tamamen doğru okunan kelimelerin oranı.
- **Türkçe karakter doğruluğu**: ç, ğ, ı, İ, ö, ş, ü harflerinin doğru çıkma oranı.
- **Sonradan düzeltme (post-correction)**: OCR çıktısını bir kelime listesine bakarak
  düzeltmek. Bulanık (fuzzy) sürümü doğru kelimeleri de bozduğu için kapalı.
- **Sezgisel yöntem (heuristic)**: Öğrenilmiş model değil, elle yazılmış kural.
- **Anlamsal segmentasyon**: Her pikseli bir sınıfa atayan model. Bu projede yok.
- **Dev / test ayrımı**: Ayarı bir veri parçasında seç, sonucu hiç bakmadığın parçada
  raporla.
- **MAE**: Ortalama mutlak hata. **Bias**: ortalama sapma; eksi ise az sayıyorum demek.
- **Ablasyon**: Bir parçayı kapatıp farkı ölçmek.
- **Pipeline / stage**: Boru hattı ve aşama. **SceneContext**: aşamalar arasında taşınan
  durum nesnesi.
- **FastAPI / uvicorn**: Python web çatısı ve onu çalıştıran sunucu.
- **CI**: Her push'ta lint ve testleri otomatik çalıştıran GitHub Actions iş akışı.
- **SHA-256**: Dosyanın parmak izi; indirilen model beklenen dosya mı diye kontrol edilir.
- **Stub (sahte) dedektör**: Testte gerçek model yerine doğru cevabı döndüren küçük sınıf.

## Olası mülakat soruları ve cevapları

**1. Bunu yapay zekâya mı yaptırdın?**
"Kodu yapay zekâ kodlama ajanlarıyla yazdırdım, bunu README'de açıkça yazıyorum. Benim
işim tasarım ve yönetimdi: gizliliğin önce gelmesi, hangi modülün atılacağı, lisans
kısıtı, neyin nasıl ölçüleceği. Her sayıyı üreten komutu çalıştırıp raporu okuyabilirim ve
kodun her parçasının ne yaptığını anlatabilirim. İsterseniz birlikte bir aşamayı açıp
üzerinden geçelim."

**2. En zayıf yanı ne?**
"Üç tane var. Küçük yüzler: 24 pikselin altında kapama yüzde 82 ve sadece 44 örnekle
ölçüldü. Plaka: gerçek bir plaka dedektörü yok, aracın alt kısmını komple kapatıyorum.
Sayma: on ve üstü
kişide tam sayıyı ancak yüzde 17 tutturuyorum; o yüzden aralık veriyorum."

**3. Gerçek ortamda neyi değiştirirdin?**
"Önce kendi çektiğim ve izinleri uygun Türkiye sokak fotoğraflarıyla bir test seti
kurardım. Plaka için izinli lisanslı, eğitilmiş bir dedektör koyardım. Bulanıklaştırmadan
sonra insan onayı adımı eklerdim. Servise kimlik doğrulama, hız sınırı ve log politikası
gerekir. Tesseract yerine daha hızlı bir OCR denerdim, çünkü sürenin yaklaşık yüzde 70'i orada."

**4. Neden YOLOv8 ya da YOLO11 kullanmadın?**
"Ultralytics'in lisansı AGPL-3.0. Onu kullansam depoyu da AGPL yapmam gerekirdi. YOLOX
Apache-2.0, ONNX dosyası resmî GitHub sürümünde duruyor."

**5. Bu çıktı KVKK ya da GDPR açısından anonim sayılır mı?**
"Hayır, bunu iddia etmiyorum. Bulanıklaştırma en iyi çaba. Her 13 yüzden biri yeterince
kapanmıyor, kapanan kişi de kıyafetinden ya da bağlamdan tanınabilir. Araç riski azaltır,
hukuki değerlendirmenin ve insan kontrolünün yerini tutmaz."

**6. Neden recall'u seçtin, precision'ı değil?**
"Hataların maliyeti eşit değil. Kaçan bir yüz gizlilik ihlali, fazladan bulanan bir ağaç
sadece biraz bilgi kaybı. Eşiği 0,9'dan 0,3'e indirince kapama yüzde 52'den 90'a yaklaştı;
bedeli de ölçtüm: bulanan alan arttı."

**7. İyileştirmeyi neden anonimleştirmeden önce yapıyorsun? Ham pikseli görmüyor mu?**
"Görüyor, ama sadece bellekte. Karanlık ya da sisli fotoğrafta dedektör yüzü bulamaz, o
yüzden önce düzeltmek gizlilik için de faydalı. Diske yazılan ve dışarı çıkan her şey
anonimleştirmeden sonra."

**8. Ham görüntünün diske yazılmadığını nereden biliyorsun?**
"Test var: `tests/test_privacy.py` çıktı ve geçici klasörlere yazılan her dosyayı tarıyor
ve bulanmamış dokuyu arıyor. API'de dosyayı multipart olarak değil ham gövde olarak
alıyorum, çünkü multipart ayrıştırıcılar büyük dosyayı geçici dosyaya yazabiliyor. OCR
geçici dosya kullanıyor ama anonimleştirmeden sonra çalışıyor."

**9. OCR sayın gerçek mi?**
"Sentetik tabelalarda gerçek: 300 çizilmiş tabela, üç zorluk seviyesi, CER 0,114. Gerçek
fotoğrafta ölçmedim ve bunu her yerde yazdım. Örnek fotoğraflardan birinde 'KITSILANO'
kelimesinin ilk harfini kaçırdı."

**10. Sözlükle düzeltme neden kapalı?**
"Denedim. Tam eşleşen sürüm CER'i 0,114'ten 0,112'ye indirdi, yani neredeyse fark yok.
Bulanık sürüm 0,121'e çıkardı çünkü doğru kelimeleri de değiştirdi: 'SUCUK EKMEK'i 'KÜÇÜK
EKMEK' yaptı. İşe yaramayan şeyi varsayılan yapmadım."

**11. Sahne bileşimi neden model değil?**
"Elimdeki iyi segmentasyon modeli SegFormer'ın ağırlıkları araştırma lisanslı, MIT pakete
koyamam. O yüzden renk kuralları yazdım ve 'segmentasyon değil' diye etiketledim.
Karşılaştırma için bir Colab defteri hazır, henüz çalıştırılmadı."

**12. Testler model olmadan nasıl çalışıyor?**
"Sahneleri kendim çiziyorum, yani her yüzün ve plakanın yerini biliyorum. Testte gerçek
dedektör yerine bu doğru kutuları döndüren sahte dedektör takıyorum. Böylece boru hattının
mantığı CI'da model indirmeden test ediliyor. Gerçek modellerle çalışan testler ayrı
işaretli ve model yoksa atlanıyor."

**13. Dersteki yapı tanıma ve GAN neden yok?**
"Yapı tanıma el yapımı özniteliklerle çalışmadı; bakış açısı ve ışık değişince eşleşme
kayboluyor. Düzgün yapmak için öğrenilmiş bir model ve referans galerisi gerekir, bu ayrı
bir proje. GAN ise mevsim değiştiriyordu: ölçülebilir bir bilgi üretmiyor ve güven üzerine
kurulu bir araçta uydurma piksel istemedim."

**14. Saymada yüzde 47 tam isabet düşük değil mi?**
"Tam isabet sert bir ölçü; artı eksi bir içinde yüzde 83. Bir ila üç kişi varsa yüzde 68 tam
isabet, on ve üstünde yüzde 17. İnsanlar birbirini kapattığı için kutu saymanın sınırı bu. Ben de tek
sayıyı kesinmiş gibi göstermeyi bıraktım: kart, gerçek sayının muhtemel aralığını da yazıyor ve
bu aralık görülmemiş fotoğrafların yüzde 86'sında tuttu. Dört ila dokuz kişide yüzde 77, hedefin biraz
altında. Tam sayı şartsa yoğunluk tahmini modeli gerekir."

**15. Hız nasıl?**
"0,66 megapiksellik görüntüde ortalama 3,50 saniye, bunun 2,45 saniyesi OCR. Küçük
dedektörle (`--fast`) 2,89 saniye. Ölçüm iki
çekirdeğe sabitlenmiş CPU'da yapıldı, GPU yok."

## Canlı demo adımları

Hazırlık (mülakattan önce, bir kez):

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
street-scene models
```

1. **Tek komutla analiz.** `street-scene analyze samples --out out`
   Söyle: "Beş lisanslı örnek fotoğrafı işliyor. Sonunda aşama başına süre tablosu
   çıkıyor." `out/avenue_traffic.annotated.jpg` dosyasını aç: "Araçların altı bulanık,
   kutular ve sayılar üstte."
2. **Sahne kartı.** `cat out/street_sign_hillside.card.json`
   Söyle: "Gizlilik bölümü kaç bölgenin kapatıldığını söylüyor. Burada iki yanlış alarm
   var, fotoğrafta insan yok; düşük eşiğin bedeli bu. Tabela 'Laguna Ave' olarak okundu."
3. **Katı mod.** `street-scene anonymize samples --strict --out out_strict`
   Söyle: "Yüzünden emin olmadığı insanın tamamını kapatıyor."
4. **Web servisi.** `make serve`, tarayıcıda `http://127.0.0.1:8000`
   Örnek fotoğraflardan birine tıkla, sonra mavi '8 cars' tabelasına bas: araçlar sarı çerçeveyle
   işaretlenir. İstersen içinde tanınabilir kimse olmayan kendi fotoğrafını ekle. Söyle: "Orijinal
   diske yazılmıyor, sayfada sadece bulanık sürüm görünüyor."
5. **Testler.** `pytest -q`
   Söyle: "143 test, model ve internet gerekmiyor. Gizlilik testleri burada."
6. **Sonuç tablosu.** README'deki tabloyu göster: "Bu tablo `reports/` içindeki JSON'lardan
   üretiliyor; elle sayı yazarsam test kırılıyor."

Demo sırasında başkasının yüzünün göründüğü bir fotoğraf yükleme.

## Dürüstlük notu

Gerçek çalıştırmadan gelen sayılar (hepsi `reports/` içinde):

- Yüz kapama yüzde 92,5 (katı yüzde 96,6), 816 yüz, Open Images V7 doğrulama kümesi.
- Plaka kapama yüzde 96,8 (araç bandı), 412 plaka; klasik plaka bulucu yüzde 30,8.
- Sayma: tam isabet yüzde 47,3, artı eksi bir yüzde 82,5, MAE 0,87; 476 COCO fotoğrafı.
- Sayım aralığı: 941 aralığın yüzde 86,3'ü gerçek sayıyı içerdi (hedef yüzde 80).
- İyileştirme: siste SSIM 0,665'den 0,901'e; 40 COCO fotoğrafı, sentetik bozulma.
- OCR: CER 0,114, kelime doğruluğu yüzde 86,2, Türkçe harf doğruluğu yüzde 86,3; 300
  **çizilmiş** tabela.
- Sahne bileşimi: gökyüzü hatası yüzde 1,6, yeşil hatası yüzde 2,7; 200 **çizilmiş** sahne.
- Süre: ortalama 3,50 saniye, iki çekirdek.
- 143 test geçiyor, ruff temiz.

Docker imajı ve testler GitHub Actions'ta her gönderimde çalışıyor.

Henüz doğrulanmayanlar:

- WIDER FACE üzerinde küçük yüz testi (Colab defteri hazır, çalıştırılmadı).
- Sahne bileşiminin SegFormer ile karşılaştırması (Colab defteri hazır, çalıştırılmadı).
- Türkiye sokak fotoğraflarında, gece çekimlerinde ve gerçek Türkçe tabela fotoğraflarında
  hiçbir ölçüm yapılmadı.
- "Ders projesinde yapı tanıma çalışmadı" bilgisi senin ders deneyimine dayanıyor; bu
  depoda yeniden ölçülmedi. Mülakatta kendi hatırladığın şekilde anlat.
