# DentaToothSeg
Laboratorio local de segmentaci?n por instancia. Mask R-CNN ResNet-50-FPN tiene dos clases (fondo y tooth) y conserva una m?scara por instancia. Inicializaci?n aleatoria con weights=None y weights_backbone=None.

## Ejecuci?n
Desde la ra?z, usando PowerShell y el entorno existente.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B scripts/train.py
.\.venv\Scripts\python.exe -B scripts/predict.py
.\.venv\Scripts\python.exe -B scripts/evaluate.py
```

train.py ejecuta exactamente un paso sint?tico por invocaci?n. --resume runs/smoke/last.pt restaura modelo, SGD, paso, configuraci?n y estados RNG de Python, CPU y CUDA antes de ejecutar otro paso. El checkpoint se sustituye at?micamente. Usar checkpoints propios. La semilla fija y la configuraci?n permiten repetir el experimento dentro del mismo entorno, pero no garantizan igualdad bit a bit entre dispositivos o versiones.

configs contiene TOML validado mediante tomllib. src/dentatoothseg contiene modelo, configuraci?n, checkpoints y adaptador COCO. scripts ofrece entradas independientes. tests usa unittest. data reserva datasets. runs contiene checkpoints. reports contiene evidencia funcional.

El smoke usa batch 1, resoluci?n 128, propuestas limitadas y umbral de puntuaci?n cero para comprobar la ruta de m?scaras con pesos aleatorios. Estos valores requieren revisi?n antes de experimentos con datos reales. evaluate.py verifica el informe funcional existente. La evaluaci?n AP de segmentaci?n queda pendiente de datos reales y pycocotools. predict.py ejecuta inferencia sint?tica sobre el checkpoint.

Dependencias presentes utilizadas: torch 2.14.1+cu126, torchvision 0.29.1+cu126, numpy y Pillow, Python 3.11.9. pycocotools es un requisito adicional del adaptador COCO y requiere autorizaci?n para instalarse. El adaptador acepta pol?gonos y RLE, comprueba correspondencia y rechaza crowd. patient_id puede ser None cuando falta, pero para particionar por paciente deben completarse identificadores estables y verificar ausencia de pacientes compartidos. El mapa COCO tooth se convierte a etiqueta 1.

Los resultados sint?ticos comprueban ejecuci?n t?cnica. La calidad de segmentaci?n dental y la utilidad cl?nica est?n pendientes de evaluaci?n.

Pr?ximo paso: seleccionar un dataset intraoral autorizado, revisar licencia y anotaciones por diente, tama?o de almacenamiento e identificadores de paciente, autorizar pycocotools y validar todos los ejemplos antes de fijar particiones por paciente. Pesos preentrenados y entrenamiento posterior requieren autorizaci?n.

## Alcance academico vigente

DentaIA Kids es un Proyecto Final de Carrera de Ingenieria de Sistemas de Informacion de la Universidad San Ignacio de Loyola. Su finalidad es exclusivamente academica, experimental y no comercial. El resultado esperado es un MVP funcional, integrado, evaluado y desplegado con frontend, backend, persistencia e inferencia real. El alcance actual excluye comercializacion, monetizacion y explotacion comercial del dataset.

La inspeccion local de muestras IOP-Compass se realiza bajo este alcance. Las obligaciones de atribucion, licencia y privacidad se conservan. La discrepancia externa v4/interna v3 se registra como procedencia. Las validaciones tecnica, experimental y clinica deben reportarse por separado.

Ver reports/academic_scope_audit.md para la actualizacion de condiciones y resultados agregados.
