# Actualizacion de alcance y auditoria academica

## Alcance y decision
Proyecto Final de Carrera de Ingenieria de Sistemas de Informacion, Universidad San Ignacio de Loyola. Finalidad academica, experimental y no comercial confirmada por el usuario. Objetivo final: MVP funcional integrado y desplegado con inferencia real.
La restriccion NonCommercial resulta compatible con la finalidad declarada y deja de ser un bloqueo para esta inspeccion local. El bloqueo por alcance indefinido de informes anteriores queda superado por esta aclaracion.

## Licencias y obligaciones concretas
Dataset: el portal oficial identifica CC BY-NC-SA 4.0. El codigo legal permite reproduccion y adaptacion no comerciales, sujetas a sus condiciones. Esto sustenta almacenamiento e inspeccion local y experimentacion academica en el alcance confirmado.
https://ditto.ing.unimore.it/iop-compass/
https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en

Al compartir material licenciado hay que conservar atribucion, licencia e indicacion de cambios; las adaptaciones distribuidas estan sujetas a ShareAlike. La licencia no concede todos los derechos de privacidad. Las condiciones de acceso autenticado no fueron inspeccionadas. No se presume que contengan una prohibicion de procesamiento.

Codigo: las licencias de dependencias y del repositorio oficial deben revisarse por componente antes de redistribuir codigo. La referencia MIT del README oficial corresponde a SegmentAnyTooth, no concede automaticamente esa licencia a todo el repositorio.
Pesos: las condiciones de pesos externos son independientes. No se descargaron pesos. El README oficial describe condiciones no comerciales para pesos SegmentAnyTooth; no se extrapolan a Mask R-CNN ni a pesos producidos localmente.
https://github.com/AImageLab-zip/IOP-Compass

Entrenamiento/evaluacion academicos: no se identifico prohibicion especifica en los terminos publicos revisados. Una autorizacion operativa posterior sigue siendo necesaria para iniciar experimentos solicitados por fases.
Despliegue: el caracter no comercial no impide por si solo desplegar un MVP academico. Antes de exponer datos, salidas o pesos deben revisarse acceso, privacidad y las condiciones que correspondan al artefacto compartido.
Distribucion de modelos propios: no se ha determinado que todo peso entrenado sea juridicamente material adaptado ni se ha verificado un permiso especifico de distribucion. Documentar procedencia y revisar ese punto antes de publicar pesos.
Documento util pendiente: texto completo de las condiciones de descarga/uso aceptadas en Ditto para IOP-Compass-v4_Samples.zip, incluidos anexos de privacidad o acuerdo de datos si se mostraron. Su ausencia no bloquea ahora la auditoria local no comercial autorizada.

## Inspeccion real de la muestra
Original D:/USER/Downloads/IOP-Compass-v4_Samples.zip, raiz IOP-Compass-v3. Discrepancia conservada como procedencia; no implica corrupcion.
25 JSON y 25 cabeceras PNG leidos en memoria, sin extraer imagenes ni mostrarlas.
PNG: 25 RGB (color type 2), profundidad 8 bits. Anchos 2416 a 6048; altos 1682 a 4032. Se inspeccionaron cabeceras, no decodificacion completa de pixeles.
Cinco carpetas de paciente, cinco IDs internos distintos, consistentes dentro de cada carpeta. Los IDs originales y case_name no se incluyen en este informe.
Vistas Center, Down, Left, Right, Upper: cinco imagenes por vista.
422 instancias, 422 contornos, cero imagenes vacias, cero instancias multiparte.
Todos los JSON tienen patient_id, case_name, annotation_count, teeth.
Cada elemento teeth tiene appearance_idx, FDI_NUM, arch, class_name, color, pixel_area, x_min, y_min, x_max, y_max, centroid_x, centroid_y, contour_count, contour, contours.
FDI_NUM es texto; contour es lista de pares; contours es lista de contornos. Todas las instancias inspeccionadas tienen un contorno y contour coincide con el primero.
annotation_count coincide con len(teeth). appearance_idx es unico por imagen. Cajas positivas dentro de dimensiones. Areas declaradas positivas y finitas; contornos de al menos tres puntos, area geometrica no nula, coordenadas finitas dentro de imagen y de caja considerando extremos inclusivos. Sin incidencias en esas comprobaciones.
Todavia pendientes: rasterizacion, concordancia pixel_area con mascara, convencion inclusiva/exclusiva de caja, autointersecciones y concordancia visual. El area geometrica no nula no prueba que un poligono sea simple.

Todas las etiquetas FDI observadas pertenecen a denticion permanente; no aparecieron codigos temporales. No permite inferir edad ni afirmar inclusion/exclusion pediatrica. Las 422 instancias son apariciones en vistas, no 422 dientes unicos entre pacientes.

## Conversion propuesta ajustada al esquema observado
Una fila teeth genera una anotacion COCO tooth. FDI_NUM y appearance_idx se preservan como metadatos originales, junto con hash de JSON, ruta relativa, paciente seudonimizado y vista.
No fusionar filas por FDI. Usar contours como representacion completa y verificar consistencia con contour. Preservar coordenadas fuente sin redondeo adicional.
Asignar IDs deterministas por ruta ordenada e indice original. Conservar mapeo privado de pacientes; usar un ID estable de grupo en splits.
Rasterizar a resolucion original con convencion comprobada, codificar RLE y derivar bbox/area desde mascara; conservar bbox/area originales para auditar diferencias. El adaptador actual exige area rasterizada con tolerancia de un pixel, por lo que pixel_area fuente no debe copiarse sin verificar.
Validar round-trip de RLE y geometria antes de convertir masivamente. No se ejecuto conversion.

## Continuidad de ingenieria
Se revisaron previamente train.py, evaluate.py, predict.py y checkpoint.py. El modo real aun debe integrarse; los ejecutores actuales son sinteticos. El prompt especifico de fase 3 no aparece en el contexto disponible. Implementar sus supuestos por iniciativa propia ampliaria un alcance no definido.
Dependencias tecnicas identificadas para esa fase: config real validada, DataLoader por instancias, splits por paciente, evaluacion independiente, guardado sin sobrescritura y reanudacion comprobada, registro de configuracion/hash/metricas/VRAM. Mantener Mask R-CNN ResNet-50-FPN y reutilizar adaptador y metricas existentes.
No se repitio smoke GPU. Esta actualizacion modifica documentacion y realiza auditoria de solo lectura; no modifica codigo de entrenamiento.

## Niveles de evidencia
Tecnica: suite sintetica de contratos, transformaciones y metricas; inspeccion estructural agregada de muestra.
Experimental: calidad predictiva en dataset separado aun pendiente.
Clinica/pediatrica: utilidad, seguridad y generalizacion infantil no validadas.
