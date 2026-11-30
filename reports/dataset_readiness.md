# Preparacion de datos DentaToothSeg
Fecha de consulta: 2026-11-29. Estado: incorporacion pendiente.

## Diagnostico y cambios
El adaptador anterior dependia de pycocotools incluso con cero instancias y admitia IDs booleanos, categorias duplicadas y RLE con dimensiones incompatibles hasta el decodificado. Ahora valida IDs enteros, referencias, categoria unica tooth, rutas, dimensiones, paciente opcional, cajas, coordenadas poligonales y longitudes RLE. Rechaza crowd. Conserva anotaciones y FDI mediante metadata(index). RLE sin comprimir se decodifica en orden Fortran. Poligonos y RLE comprimido utilizan la API COCO.

Cada anotacion produce una mascara independiente, incluso si se superponen. Un poligono multiparte dentro de la misma anotacion se une como una sola instancia. Se comprueba que las cajas contengan sus mascaras. El area opcional se contrasta con el area rasterizada con tolerancia de un pixel; datasets con area geometrica de poligonos requieren documentar esa convencion y recalcular el campo derivado conservando el original.

No se aplica orientacion EXIF ni aumentos independientes. model_target selecciona boxes float32, labels int64 y masks uint8. collate_instances conserva listas de imagenes y targets. Una prueba ejecuta GeneralizedRCNNTransform en CPU y verifica que cajas y mascaras escalen juntas. Aumentos futuros deben operar conjuntamente y validarse con fixtures de geometria conocida.

Pruebas: 11 descubiertas, 10 aprobadas, 1 omitida por dependencia. La prueba omitida compara rasterizacion de poligonos y RLE comprimido contra pycocotools. El smoke anterior no se repitio. Modelo, entrenamiento y checkpoint anteriores no fueron editados.

## Dependencia propuesta
pycocotools==2.0.11, PyPI oficial. Existe wheel cp311-cp311-win_amd64. Motivo: rasterizacion COCO compatible, RLE comprimido y futura evaluacion AP. Instalacion pendiente de autorizacion.
https://pypi.org/project/pycocotools/2.0.11/

## Auditoria documental de IOP-Compass
El portal declara 5.000 PNG RGB de 1.000 pacientes, cinco vistas por paciente, derivados de Bite2Text y adquiridos en dos laboratorios. Acceso mediante cuenta. La URL publica conduce al portal; el enlace del archivo autenticado no fue verificable.
https://ditto.ing.unimore.it/iop-compass/

El articulo anuncia mascaras por instancia con FDI y particiones congeladas disjuntas por paciente. Los manifiestos exactos, proporciones y version de la entrega no fueron inspeccionados. Edad, distribucion pediatrica, denticion mixta y demografia no quedaron verificadas.
https://iris.unimore.it/handle/11380/1416248

El adaptador oficial espera carpetas Patient_<pid>, PNG y JSON por vista. Interpreta teeth con contours/contour, FDI_NUM/fdi/label, appearance_idx, cajas y area; tambien acepta shapes estilo LabelMe. Esto verifica formatos soportados por el codigo publico, pero el archivo descargable concreto sigue sin inspeccionar. Hay identificadores derivados de carpeta y campos de paciente internos. Preservar solo identificadores seudonimizados en informes compartidos.
https://raw.githubusercontent.com/AImageLab-zip/IOP-Compass/main/src/iop_compass/data/adapter.py

Licencia y restricciones de entrenamiento del dataset: NO VERIFICADAS. El README describe licencias de componentes y pesos externos, que no establecen la licencia del dataset. La licencia de metadatos/publicaciones del repositorio institucional tampoco establece permiso sobre imagenes. Revisar condiciones mostradas al acceder al portal y conservar una copia antes de uso.
https://github.com/AImageLab-zip/IOP-Compass/blob/main/README.md

## Conversion propuesta
Implementar convert_iop_compass.py despues de inspeccionar un ejemplo autorizado y fijar la version del export. El conversor debera recorrer rutas ordenadas, asignar IDs COCO deterministas y mantener un mapa a identificadores originales. Emitir categoria 1 tooth y conservar FDI como atributo, sin fusionar dientes que compartan FDI. Agrupar contornos solo cuando correspondan a una misma instancia original. Para LabelMe exigir definicion de group_id y tratamiento de agujeros.

Conservar JSON original, coordenadas y FDI originales en un manifiesto complementario. Fijar reglas de rasterizacion, escala, orientacion y topologia antes de convertir. Si existen mascaras originales, codificarlas en RLE sin perdida; si solo existen contornos, comparar rasterizacion contra la implementacion oficial en fixtures antes de elegirla. Derivar bbox y area de cada mascara rasterizada y registrar diferencias respecto al original. Una conversion directa de contornos a poligonos COCO puede cambiar bordes o perder agujeros.

## Esquema de metadatos propuesto
Un manifiesto JSONL versionado por imagen con:
- schema_version, dataset_name, dataset_version, source_url, archive_sha256, converter_version.
- original_image_id, image_id, patient_id (seudonimo o null), file_name, image_sha256.
- width, height, view_original, view_normalized, official_split.
- instances: annotation_id, original_instance_id, category_id=1, category_name=tooth.
- Cada instancia conserva fdi_original, fdi_normalized (o null), original_annotation_path, original_annotation_sha256, segmentation COCO RLE, bbox y area derivados.
- conversion_warnings y licencia identificada en metadatos de dataset.
FDI se conserva como dato auxiliar. Validar temporales 51-55/61-65/71-75/81-85 y permanentes 11-18/21-28/31-38/41-48. Valores desconocidos se conservan con advertencia y fdi_normalized=null.

## Particiones
Priorizar los manifiestos oficiales y comprobar intersecciones vacias de patient_id, IDs de imagen y hashes entre train/validation/test. Mantener juntas todas las vistas y visitas del paciente. Si los manifiestos no estan disponibles, propuesta local 70/15/15 por pacientes, orden estable y semilla 42, congelada junto al hash del manifiesto. Revisar distribucion por vista y, cuando existan, edad/denticion y centro. Los porcentajes son una propuesta local, no particiones oficiales verificadas.
Los casos sin paciente identificable quedan pendientes de asignacion; no es posible afirmar ausencia de fuga usando solo IDs de imagen. Duplicados entre pacientes requieren revision. No reconstruir identidad personal.

## Auditoria ejecutable
scripts/audit_dataset.py recibe COCO convertido y registra cantidades, pacientes identificables, vistas, dimensiones, clases, errores, imagenes corruptas y hash del JSON. Devuelve codigo 1 si hay errores o decodificado bloqueado. Ante esquema invalido informa que la auditoria de mascaras esta incompleta. Cuenta mascaras vacias detectadas hasta el primer error de cada imagen; no ofrece un censo completo de todos los defectos cuando existen errores. La salida passed valida contratos tecnicos, no licencia ni adecuacion clinica.

## Comandos propuestos, pendientes de autorizacion
Desde la raiz del laboratorio:
```powershell
# Acceder al portal y revisar las condiciones de la descarga autenticada.
Start-Process 'https://ditto.ing.unimore.it/iop-compass/'
# Una vez autorizado y conocido el enlace real del archivo:
# Invoke-WebRequest -Uri $authorizedArchiveUrl -OutFile data/iop-compass-release.zip
Get-FileHash data/iop-compass-release.zip -Algorithm SHA256

# Solo tras autorizar instalacion:
.\.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple --only-binary=:all: --no-deps pycocotools==2.0.11
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v

# Tras inspeccionar el export e implementar/verificar el conversor:
.\.venv\Scripts\python.exe -B scripts/audit_dataset.py --root data/iop-compass/images --annotations data/iop-compass/instances.json --output reports/iop-compass-audit.json
```
No existe aun un comando de conversion ejecutable porque la estructura del archivo y las reglas de rasterizacion requieren inspeccion.

## Bloqueantes
Licencia del dataset, acceso autenticado, estructura real/version, inspeccion de anotaciones, instalacion autorizada y prueba COCO omitida, verificacion de manifiestos oficiales y adecuacion pediatrica. Validacion completa del adaptador pendiente hasta ejecutar la prueba con API oficial. Sin resultados clinicos.


## Actualizacion de continuidad
El usuario ha confirmado finalidad academica, experimental y no comercial USIL. El bloqueo previo por alcance comercial indefinido queda superado. Consultar academic_scope_audit.md para inspeccion local autorizada y evidencia actual. Los resultados anteriores se conservan como registro historico.
