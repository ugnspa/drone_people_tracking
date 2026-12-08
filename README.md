# Žmonių skaičiavimas termovizoriniuose drono įrašuose

Projektas skirtas eksperimentams su įrašyta ir teisėtai naudojama testavimo medžiaga. Kiekvienas bandymas turi atskirą sekimo būseną. ID ir požymių vektoriai galioja tik tame bandyme.

Architektūrą renkamės pirmiausia pagal žmonių aptikimo tikslumą ir skaičiavimo paklaidą. Vertiname ir pašalinius objektus, klaidingai pažymėtus kaip žmonės, ir praleistus žmones. Apdorojimo spartą fiksuojame kaip antrinį rodiklį.

## Architektūra ir komponentai

```text
Termovizorinis MP4 → kadrų dekodavimas → žmonių aptikimas
                                            ├→ aptikimo metrikos
                                            └→ confidence filtras
                                               → sekimas (pasirinktinai GMC ir Re-ID)
                                               → skaičiavimas
                                               → kadrų rezultatai ir suvestinė
                                                  ├→ apdorotas MP4 (pasirinktinai)
                                                  └→ sekimo ir skaičiavimo metrikos
```

| Komponentas | Failas | Atsakomybė |
|---|---|---|
| Vaizdo įvestis | `pipeline.py` | Su PyAV dekoduoja termovizorinio MP4 kadrus ir nuskaito kadrų dažnį bei matmenis. |
| Aptikimas | `components/detection.py` | Paleidžia pasirinktą iš keturių termovizorinių modelių. Žmonių rėmelius grąžina vienodu formatu su aptikimo balais. |
| Sekimas | `components/tracking.py` | ByteTrack arba BoT-SORT susieja aptikimus tarp kadrų ir priskiria anoniminius sekimo ID. Sekiklis atnaujinamas ir kadruose be aptikimų. |
| Kameros judesio kompensavimas (GMC) | `components/tracking.py` | BoT-SORT parinktis, kuri padeda susieti takelius judant kamerai. Galima išjungti arba naudoti Sparse Optical Flow ar ECC. |
| Pakartotinis susiejimas (Re-ID) | `components/tracking.py` | Pasirinktinai BoT-SORT į susiejimą įtraukia žmonių rėmelių išvaizdos požymius. |
| Skaičiavimas | `components/counting.py` | Skaičiuoja patvirtintus sekimo ID arba, `identities` režimu, pagal išvaizdą susieja naujus ir pasibaigusius takelius bei skaičiuoja įvertintas unikalias tapatybes. Žmogus įskaičiuojamas tik po `min_track_frames` sekimo kadrų. |
| Vizualizavimas ir MP4 | `components/video.py` | Piešia aptikimų rėmelius, priskirtus ID, kadro aptikimų skaičių ir bendrą pasirinktą skaičių. Su PyAV sugeneruoja MP4, jei nurodytas išvesties kelias. |
| Vertinimas | `metrics.py` | Pagal anotacijas įvertina aptikimą, sekimą, ID atkūrimą ir skaičiavimo paklaidą. |

`config.py` nustato komponentus ir jų parametrus. `pipeline.py` funkcija `process_video` jungia komponentus ir kiekvienam įrašui inicializuoja atskirą būseną. `main.py` ją kviečia vienam įrašui, o `experiment.py` kartoja bandymus su pasirinktomis kombinacijomis, skaičiuoja metrikas ir pildo CSV. Tą pačią funkciją gali kviesti būsima UI.

### Realizavimo alternatyvos

| Komponentas | Projekte realizuotos alternatyvos | Pasirinkimas |
|---|---|---|
| Vaizdo nuskaitymas | PyAV dekoduoja termovizorinį MP4. | Fiksuota realizacija. |
| Žmonių aptikimas | RT-DETR-L Thermal UAV, YOLO12-L Thermal UAV, YOLOv8-s UAV Thermal ir papildomai apmokytas YOLO12-L su foniniais kadrais. | `detector`: `rtdetr_l`, `yolo12l`, `uav_yolov8s`, `yolo12l_bg`. |
| Žmonių sekimas | Ultralytics BoT-SORT ir ByteTrack. | `tracker`: `botsort`, `bytetrack`. |
| Kameros judesio kompensavimas (GMC) | Be GMC, Sparse Optical Flow arba ECC. | `gmc`: `none`, `sparse`, `ecc`. ByteTrack palaiko `none`. |
| Pakartotinis susiejimas (Re-ID) | Be Re-ID arba BoT-SORT integruotas Re-ID su ONNX išvaizdos koduotuvu. | `reid`: `none`, `integrated`. ByteTrack palaiko `none`. |
| Unikalių žmonių skaičiavimas | Patvirtintų sekimo ID skaičius arba vieno įrašo anoniminių tapatybių registras, susiejantis naujus takelius su pasibaigusiais. Trumpi takeliai atmetami pagal minimalų ilgį. | `counting`: `track_ids`, `identities`. Registrui reikia `reid="integrated"`. Minimalus ilgis – `min_track_frames`. |
| Rezultatų vizualizavimas | OpenCV piešia aptikimų rėmelius, ID ir skaičius. | Fiksuota realizacija. |
| Rezultatų eksportavimas | PyAV įrašo MP4, pagal numatytąją konfigūraciją naudodama H.264. Eksperimentų suvestinės rašomos į CSV. | MP4 kodavimą parenka `video_codec`. Eksperimentuose MP4 įjungia `EXPERIMENT_WRITE_VIDEO`. |

Tapatybių registras kuriamas iš naujo kiekvienam įrašui ir baigus bandymą lieka tik jo išvesti ID ir skaičiai.

## Modeliai

| Pasirinkimas | Architektūra, duomenys ir leidimo žyma | Kur padėti atsisiųstus failus |
|---|---|---|
| `rtdetr_l` | Ultralytics RT-DETR-L, HIT-UAV išvestinis rinkinys. Leidėjas Hugging Face nurodo MIT. [Svoriai](https://huggingface.co/Kiuyha/rtdetrv2-human-detection-thermal-uav/resolve/2e6ebe9/best.pt), [mokymo konfigūracija](https://github.com/kiuyha/Aerial-Thermal-Detection-RT-DETRv2-and-YOLOv12/blob/main/RT-DETRv2/args.yaml) | `models/rtdetr_l_hituav.pt` |
| `yolo12l` | Ultralytics YOLO12-L, HIT-UAV išvestinis rinkinys. Leidėjas Hugging Face nurodo MIT. [Svoriai](https://huggingface.co/Kiuyha/yolov12-human-detection-thermal-uav/resolve/77b71aa/best.pt), [mokymo konfigūracija](https://github.com/kiuyha/Aerial-Thermal-Detection-RT-DETRv2-and-YOLOv12/blob/main/YOLOv12/args.yaml) | `models/yolo12l_hituav.pt` |
| `uav_yolov8s` | Ultralytics YOLOv8-s, apmokytas su autoriaus termovizoriniais drono vaizdais ir dalimi RGB kadrų. Autoriaus repozitorijoje nurodyta MIT licencija. [Modelio aprašas](https://github.com/morexulo/uav-thermal-person-detector#models), [svoriai](https://raw.githubusercontent.com/morexulo/uav-thermal-person-detector/main/models/best_uav_fast.pt) | `models/uav-yolo8s.pt` |
| `yolo12l_bg` | `yolo12l` papildomai apmokytas 10 epochų su [Kiuyha HIT-UAV rinkiniu](https://huggingface.co/datasets/Kiuyha/hit-uav-thermal-human-detection) (tik klasė „person“) ir 184 kadrais be žmonių iš T1. Mokymo eiga aprašyta ataskaitoje. Remiasi Kiuyha (MIT) ir Ultralytics (AGPL-3.0) modeliais. | `models/yolo12l_bg.pt` (yra repozitorijoje) |
| Re-ID koduotuvas | Ultralytics YOLO26n ReID, ONNX, naudojamas tik BoT-SORT asociacijoms ir, pasirinktinai, takelių susiejimui. [Svoriai](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-reid.onnx), [Ultralytics licencijos](https://www.ultralytics.com/license) | `models/yolo26n-reid.onnx` |

Pirmojo kandidato autorius vartoja pavadinimą RT-DETRv2. Viešoje mokymo konfigūracijoje nurodytas `rtdetr-l.pt`, todėl eksperimente jis žymimas RT-DETR-L. Abiejų Kiuyha svorių kortelės turi leidėjo MIT žymą. Prieš perskirstydami svorius atskirai įvertinkite pradinių Ultralytics modelių licencijos sąlygas. [Kiuyha projekto aprašas](https://github.com/kiuyha/Aerial-Thermal-Detection-RT-DETRv2-and-YOLOv12), [Ultralytics licencijos](https://www.ultralytics.com/license)

Numatytasis modelis yra **`yolo12l_bg`**. Jis pasirinktas po viso įrašo eksperimentų su anotacijomis (T1, T2, T3). Ankstesnis RT-DETR-L pasirinkimas rėmėsi kontroliniu tyrimu su 15 žmonių rėmelių (`aerial_study.py`). Pilnuose įrašuose YOLO12-L sekė geriau (IDF1 0,28 prieš 0,15 T2 įraše), o papildomas mokymas su foniniais kadrais beveik dvigubai padidino mAP50 (T2 0,21 → 0,43, T3 0,31 → 0,50).

### Galutinė konfigūracija

| Parametras | Reikšmė |
|---|---|
| `detector`, `imgsz`, `confidence` | `yolo12l_bg`, 640, 0,25 |
| `tracker`, `gmc`, `reid` | `botsort`, `sparse`, `integrated` |
| `new_track_thresh`, `track_buffer` | 0,45, 30 |
| `counting`, `identity_similarity`, `identity_max_gap` | `identities`, 0,90, 900 |
| `min_track_frames` | 30 (1 s) |

| Rezultatas | Originali konfigūracija (RT-DETR-L, 0,75) | Galutinė konfigūracija |
|---|---|---|
| IDF1 T2 / T3 | 0,197 / – | 0,456 / 0,429 |
| mAP50 T2 / T3 | 0,214 / – | 0,432 / 0,505 |
| Suskaičiuota T2 / T3 (tikra 40 / 132) | 157 / 1 | 49 / 61 |
| Apdorojimo sparta (tas pats kompiuteris) | ~5 kadrai/s | ~10 kadrų/s |

Originali konfigūracija su anotacijomis vertinta tik T2 įraše; T3 jai žinomas tik suskaičiuotų žmonių skaičius. Ataskaita su visais etapais ir apribojimais: [`docs/eksperimentu_ataskaita.docx`](docs/eksperimentu_ataskaita.docx), visi bandymai: [`docs/eksperimentu_rezultatai.xlsx`](docs/eksperimentu_rezultatai.xlsx).

## Paleidimas

### Vietinė naršyklės sąsaja

Įdiekite priklausomybes pagal `requirements.txt` (į projekto `.venv` arba sistemos Python – `start.bat` naudoja `.venv`, o jos neradęs – `python` iš PATH). `models/yolo12l_bg.pt` yra repozitorijoje; Re-ID svorius įdėkite į `models/` pagal aukščiau pateiktą lentelę. Dukart spustelėkite `start.bat` projekto kataloge arba paleiskite jį „PowerShell“ terminale.

```powershell
.\start.bat
```

Atidarykite [vietinę sąsają](http://127.0.0.1:8000). Pasirinkite vieną termovizorinį MP4 failą iki 300 MiB ir spauskite **Įkelti ir analizuoti**. Palikite skirtuką atidarytą iki pabaigos. Įkeliant rodomas perduotos failo dalies procentas, o analizuojant – apdorotų kadrų skaičius ir procentas, kai žinomas bendras kadrų skaičius. Baigus rodomas įvertintas žmonių skaičius ir anotuotas MP4, kurį galima peržiūrėti bei atsisiųsti. Kita sėkminga analizė pakeičia ankstesnį rezultatą. Sustabdžius serverį, laikini failai išvalomi.

Sąsaja pagal nutylėjimą vykdo analizę CPU. Jei įdiegta veikianti CUDA palaikanti PyTorch versija, naudokite `.\start.bat --device cuda:0` – CPU su YOLO12-L analizė gerokai lėtesnė. Re-ID įrenginį nustato `reid_device` faile `config.py`: `"cuda"` reikalauja `onnxruntime-gpu`, be jo nustatykite `"cpu"`. Komanda `.\start.bat --port 8001` pakeičia vietinį prievadą. Serverį sustabdysite terminale paspaudę `Ctrl+C`.

#### Sąsajos etapai

Ekrano nuotraukose naudojamas sintetinis termovizorinis įrašas.

**Pasirinktas failas**

![Įkėlimo kortelėje pasirinktas MP4 failas ir aktyvus mygtukas „Įkelti ir analizuoti“](docs/screenshots/01-file-selected.jpg)

**Vyksta analizė**

![Analizės juosta rodo 20 procentų ir 18 apdorotų kadrų iš 90](docs/screenshots/02-analysis-in-progress.jpg)

**Analizė baigta**

![Rezultato kortelėje matomas anotuotas vaizdo įrašas, žmonių skaičiaus įvertis ir atsisiuntimo nuoroda](docs/screenshots/03-results-ready.jpg)

### Paleidimas iš „PyCharm“

1. PyCharm pasirinkite 64 bitų Python 3.13 ar naujesnį interpretatorių ir sukurkite projekto virtualią aplinką. Joje įdiekite priklausomybes su `python -m pip install -r requirements.txt`.
2. Sudėkite failus į `models/`, įrašus į `data/videos/`. Dabartinis `INPUT` yra `data/videos/T3.MP4`. `T1-from50.MP4` prasideda ties originalaus `T1.MP4` 00:50. Galutiniuose eksperimentuose naudojami `T2.MP4` ir `T3.MP4`: T1 kadrai panaudoti `yolo12l_bg` mokymui, todėl T1 vertinimui nebenaudojamas. Jei turite originalaus T1 anotacijas, apkarpytam įrašui praleiskite pirmų 1 500 kadrų eilutes ir iš likusių kadrų numerių atimkite 1 500.
3. Vienam bandymui pakeiskite `INPUT`, `OUTPUT` ir `RUN` faile `config.py`. Paleiskite `main.py` per **Run**.
4. Eksperimentams `EXPERIMENT_VIDEOS` susiekite kiekvieną MP4 su anotacijų CSV arba `None`. `EXPERIMENT_GRID` gali būti vienas tinklelis (žodynas, išbandomi visi deriniai) arba tinklelių sąrašas (etapinis tyrimas, kiekvienas etapas keičia vieną dalyką). Pvz. `[{"confidence": [0.25, 0.35]}, {"min_track_frames": [15, 30, 60]}]`. Sąraše nepaminėtas parametras paveldimas iš `RUN`; `[{}]` paleidžia tik `RUN` po kartą kiekvienam įrašui. Paleiskite `experiment.py` per **Run**.

Su NVIDIA GPU naudokite `device="cuda:0"` ir CUDA palaikančią PyTorch versiją. Re-ID GPU reikalauja `onnxruntime-gpu` vietoje `onnxruntime` (`pip uninstall onnxruntime` ir `pip install onnxruntime-gpu`), tada `reid_device="cuda"`; be jo nustatykite `reid_device="cpu"`. Šiame Windows projekte patikrinta CUDA 13.2 versija. Ją įdiegsite virtualioje aplinkoje su `python -m pip install "torch==2.15.0+cu132" "torchvision==0.29.2+cu132" --index-url https://download.pytorch.org/whl/cu132`. CPU aplinkoje nustatykite `device="cpu"`.

Numatytasis tinklelis `[{}]` paleidžia galutinę konfigūraciją po kartą kiekvienam įrašui. Su ByteTrack galimi tik `gmc="none"` ir `reid="none"`. Su BoT-SORT galima rinktis `none`, `sparse` arba `ecc`. Režimui `counting="identities"` reikia `reid="integrated"`. Tinklelis pašalina nesuderinamus derinius ir kartotinius derinius, kurie skiriasi vien neaktyviais parametrais. `nms_iou` taikomas YOLO detektoriams, o RT-DETR naudoja dekoderio užklausas. `imgsz` turi dalytis iš 32.

Kiekvienas baigtas bandymas pridedamas prie `results/experiments_annotations.csv` (stulpeliai atskirti `;`, kad lietuviškas Excel atidarytų lentelę). Nauji paleidimai pažymimi atskira `batch` reikšme. Jau atlikti bandymai (tas pats įrašas, anotacijos ir nustatymai) praleidžiami, todėl nutrauktas tyrimas (`Ctrl+C`) tęsiamas nuo ten, kur sustojo. Kol vyksta eksperimentai, CSV failo neatidarykite Excel. Nustatymas `EXPERIMENT_WRITE_VIDEO = True` išsaugo bandymų MP4 atskirame partijos kataloge. Laikas ir FPS apima dekodavimą, inferenciją, sekimą, skaičiavimą ir, jei įjungta, anotavimą bei kodavimą. Modelio įkėlimas ir metrikų skaičiavimas į šį intervalą nepatenka.

## Konfigūracijos parametrai

| Parametras | Reikšmė |
|---|---|
| `detector`, `tracker` | Aptikimo modelis ir sekimo algoritmas. |
| `gmc` | Kameros judesio kompensavimas BoT-SORT sekiklyje. `none` išjungia kompensavimą, `sparse` seka atrinktus vaizdo taškus, `ecc` gretimus kadrus lygiuoja pagal vaizdo intensyvumus. |
| `reid`, `reid_model`, `reid_device` | Ar BoT-SORT naudoja išvaizdos požymius, iš kur įkelti koduotuvą ir kur jį vykdyti. |
| `counting` | `track_ids` skaičiuoja patvirtintus sekimo ID. `identities` gali priskirti tą pačią anoniminę tapatybę keliems nuosekliems takeliams. |
| `device`, `imgsz` | Detektoriaus vykdymo įrenginys (`cpu`, `cuda:0`) ir inferencijos dydis pikseliais. |
| `inference_conf`, `confidence` | Pirmasis nustato, nuo kokio balo išsaugomi detektoriaus kandidatai mAP vertinimui. Antrasis nustato, kurie kandidatai perduodami sekikliui, piešiami vaizde ir naudojami Precision bei Recall. |
| `nms_iou`, `max_detections` | YOLO sutampančių rėmelių slopinimo IoU slenkstis ir didžiausias detektoriaus grąžinamų aptikimų skaičius kadre. IoU yra dviejų rėmelių sankirtos ploto ir jų sąjungos ploto santykis. |
| `track_high_thresh`, `track_low_thresh` | Pirmosios sekimo asociacijos apatinė riba ir antrosios asociacijos apatinė riba. Antrajai asociacijai naudojami aptikimai tarp šių ribų, kuriuos praleido ir `confidence` filtras. |
| `new_track_thresh`, `match_thresh` | Minimalus balas naujam takeliui ir didžiausia pirmosios asociacijos kaina. Didesnė `match_thresh` reikšmė leidžia laisvesnį susiejimą. `new_track_thresh` veikia tik tada, kai jis didesnis už `confidence`. |
| `track_buffer`, `fuse_score` | Kiek kadrų laikyti prarastą takelį ir ar į asociacijos kainą įtraukti aptikimo balą. |
| `proximity_thresh`, `appearance_thresh` | BoT-SORT erdvinio sutapimo ir išvaizdos atitikimo slenksčiai. Išvaizda naudojama tik tada, kai pora atitinka abi sąlygas. |
| `identity_similarity`, `identity_max_gap` | Minimalus kosinusinis išvaizdos požymių panašumas ir didžiausias tarpas kadrais siejant naują takelį su pasibaigusiu. Taikoma tik `identities` režimu. |
| `min_track_frames` | Kiek kadrų tapatybė turi būti sekama, kad būtų įskaičiuota. Keičia tik skaičių, ne ID ir ne IDF1. 1 – skaičiuojami visi takeliai. |
| `video_codec` | Išvesties MP4 koduotuvas. Numatytasis `libx264` koduoja H.264. |
| `mot_iou`, `recovery_gap` | Minimalus anotacijos ir sekimo rėmelio IoU vertinant sekimą bei mažiausias kadrų be tos anotacijos skaičius, nuo kurio vertinamas ID atkūrimas. Abu parametrai nustatomi `EVALUATION`. |

## Anotacijos ir metrikos

T1, T2 ir T3 anotacijos sudarytos CVAT programoje Track režimu (žymė `person`), eksportuotos MOT 1.1 formatu ir konvertuotos į toliau aprašytą CSV formatą. Anotavimo eiga aprašyta ataskaitoje.

Anotuokite visus žmones visuose dekoduotuose kadruose. Kadrų numeracija prasideda nuo 1, o to paties žmogaus sveikasis teigiamas `person_id` išlieka per visą įrašą. `x,y` žymi kairį viršutinį kampą pikseliais, `width,height` žymi rėmelio dydį. Kadrai be žmonių eilučių neturi.

```csv
frame,person_id,x,y,width,height
1,1,160,91,16,30
2,1,162,94,16,30
2,2,340,141,12,24
```

| CSV stulpelis | Kaip skaičiuojamas |
|---|---|
| `map50`, `map50_95` | COCOeval surikiuoja aptikimus pagal balą ir skaičiuoja AP iš interpoliuotos Precision–Recall kreivės. `map50` naudoja IoU 0,50. `map50_95` vidurkina AP per dešimt IoU slenksčių nuo 0,50 iki 0,95 kas 0,05. Vertinama žmonių klasė. |
| `precision50`, `recall50` | Ties `confidence` ir IoU 0,50. Precision = teisingi aptikimai / įvertinti aptikimai. Recall = teisingi aptikimai / visi anotuoti žmonių rėmeliai. |
| `idf1` | `motmetrics` susieja prognozuotus ID su anotacijų ID per visą įrašą. IDF1 = `2 × IDTP / (2 × IDTP + IDFP + IDFN)`. Šie dydžiai skaičiuoja teisingai sutapatintus, klaidingai sutapatintus ir praleistus atvejus kadrų lygiu, taikant `mot_iou`. |
| `id_switches` | Kiek kartų `motmetrics` užfiksuoja, kad tam pačiam anotuotam žmogui priskirtas kitas sekimo ID. |
| `recovery_attempts`, `id_recovery_accuracy` | Bandymas įskaitomas, jei žmogus buvo susietas su ID paskutiniame kadre prieš dingimą ir sugrįžta po bent `recovery_gap` kadrų be jo anotacijos. Tikslumas = sėkmingi atkūrimai / bandymai. Sėkmei reikia to paties ID pirmame anotacijos sugrįžimo kadre. |
| `identity_idf1`, `identity_recovery_accuracy` | Tos pačios formulės, taikomos po takelių susiejimo `identities` režimu. Atkūrimo bandymai iš naujo nustatomi pagal susietus ID. |
| `ground_truth_count`, `track_id_count` | Atitinkamai unikalių anotacijų `person_id` ir unikalių patvirtintų sekimo ID skaičius visame įraše. |
| `estimated_identity_count`, `selected_count` | Pirmasis skaičiuoja unikalias tapatybes po takelių susiejimo ir pildomas `identities` režimu. Antrasis yra pasirinkto režimo skaičius, pagal kurį vertinama paklaida. |
| `absolute_count_error`, `percent_count_error` | Absoliuti paklaida = absoliutus `selected_count − ground_truth_count` skirtumas. Procentinė paklaida = `100 × absolute_count_error / ground_truth_count`. Pavyzdžiui, 12 vietoje 10 reiškia 2 žmonių arba 20 % paklaidą. |
| `duration_seconds`, `processing_fps` | Apdorojimo trukmė sekundėmis ir `frame_count / duration_seconds`. |

Aptikimo metrikoms naudojami rėmeliai prieš sekimą. COCOeval kiekviename kadre vertina iki 100 aukščiausio balo aptikimų. mAP, Precision, Recall, IDF1 ir atkūrimo tikslumas pateikiami skalėje nuo 0 iki 1, o procentinė skaičiavimo paklaida pateikiama procentais.

Kai anotacijų kelias yra `None`, tikslumo stulpeliai lieka tušti. Neapibrėžtos metrikos taip pat lieka tuščios, pavyzdžiui, procentinė paklaida, kai anotuotų žmonių skaičius lygus nuliui, arba atkūrimo tikslumas, kai nebuvo atkūrimo bandymų. Lyginant architektūras pagrindinis kriterijus yra pasirinkto skaičiavimo metodo paklaida tuose pačiuose anotacijų rinkiniuose. Po takelių susiejimo vienas žmogus vis dar gali gauti kelias tapatybes, o keli žmonės gali būti klaidingai susieti su viena tapatybe.

## Sąsaja ir ribos

`process_video(input_path, output_path, config)` naudojama abiejų paleidimų ir tinka būsimai UI. Perduokite `output_path=None`, kai MP4 nereikia. Grąžinamos suvestinės ir kadrų sąrašas dekodavimo tvarka. `detections` eilutės yra `x1,y1,x2,y2,score`, `tracks` eilutės yra `x1,y1,x2,y2,track_id,score`, o `identity_ids` sulygiuoti su takelių eilutėmis. Rėmeliai vaizduojami nuo `confidence`. Nesusieti aptikimų rėmeliai vaizduojami be ID.

MP4 išlaiko pikselių matmenis ir pastovių kadrų dažnio įrašų FPS. Kintamo dažnio įrašas išvedamas pastoviu vidutiniu dažniu. Garso srautas praleidžiamas. Kadrų rezultatai laikomi atmintyje, todėl tyrimui patogiau naudoti trumpesnius klipus. Re-ID koduotuvo ir GMC patikimumą termovizorinėse scenose reikia patikrinti su anotacijomis. Vieno įrašo ID atkūrimo metrika matuoja tęstinumą visoje architektūroje, įskaitant atvejus, kai ID išlaikomas vien judesio modeliu.


## Kontrolinis aptikimo tyrimas

`aerial_study.py` palygina tris detektorius keturiomis raiškomis ir aštuoniais pasitikėjimo slenksčiais. Jis taip pat išbando du detektorių sutapimo filtrus. Paleiskite per PyCharm **Run** su originaliais `T1.MP4`, `T2.MP4` ir `T3.MP4` failais kataloge `data/videos/`.

`data/annotations/aerial-study.json` turi ranka patikrintas 34 originalių kadrų sritis ir 15 žmonių rėmelių. Šviečiantys stulpai įtraukti kaip scena be žmonių `T1_glowing_posts`. Modeliai gauna pilnus kadrus. Vertinami tik aptikimai, kurių centrai patenka į nurodytas sritis. `results/detection-study/comparison.csv` pateikia rezultatus ties IoU 0,50 ir atskirų scenų suvestines. `review.png` rankinius rėmelius žymi mėlynai, o aptikimus žaliai. Kontrolinė imtis skirta modelio ir parametrų atrankai. Viso įrašo sekimo bei žmonių skaičiavimo vertinimui reikia atskirų anotacijų.

## Sistemos architektūros diagrama

```mermaid
flowchart TD
    subgraph INPUTS["Įvestis ir aptikimas"]
        VIDEO("Termovizorinis MP4")
        DECODE("Vaizdo nuskaitymas<br/>PyAV")
        DETECT("Žmonių aptikimas<br/>YOLO12-L + foniniai kadrai · RT-DETR-L · YOLO12-L · YOLOv8-s UAV")
        VIDEO --> DECODE --> DETECT
    end

    subgraph TRACKING["Sekimas ir skaičiavimas"]
        GMC("Kameros judesio kompensavimas<br/>Be GMC · Sparse Optical Flow · ECC")
        TRACK("Žmonių sekimas<br/>BoT-SORT · ByteTrack")
        REID("Pakartotinis susiejimas<br/>Be Re-ID · BoT-SORT Re-ID su ONNX")
        COUNT("Žmonių skaičiavimas<br/>Sekimo ID · tapatybių registras · min. takelio ilgis")
        GMC -. "BoT-SORT parinktis" .-> TRACK
        REID -. "BoT-SORT parinktis" .-> TRACK
        TRACK --> COUNT
    end

    subgraph OUTPUTS["Rezultatai ir vertinimas"]
        RESULT("Kadrų duomenys ir suvestinė<br/>Aptikimai, takeliai, ID ir skaičiai")
        DRAW("Vizualizavimas<br/>OpenCV")
        EVAL("Eksperimentų metrikos<br/>COCOeval · motmetrics · skaičiavimo paklaida")
        MP4("Anotuotas MP4<br/>PyAV · H.264 pagal nutylėjimą")
        CSV("Eksperimentų CSV<br/>Parametrai, metrikos ir našumas")
        RESULT -->|"Pasirinktinai"| DRAW --> MP4
        RESULT --> EVAL --> CSV
    end

    DETECT -->|"Aptikimai nuo confidence slenksčio"| TRACK
    COUNT --> RESULT
    DETECT -. "Aptikimai prieš sekimą" .-> RESULT

    classDef input fill:#EAF3FA,stroke:#7796AE,color:#1E3348
    classDef tracking fill:#EEEDF8,stroke:#8B83AD,color:#2D2845
    classDef optional fill:#F5F2FA,stroke:#A097BA,color:#382D48
    classDef output fill:#E8F4EE,stroke:#769A87,color:#213B30
    class VIDEO,DECODE,DETECT input
    class TRACK,COUNT tracking
    class GMC,REID optional
    class RESULT,DRAW,EVAL,MP4,CSV output
```