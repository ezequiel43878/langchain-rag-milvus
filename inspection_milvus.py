from pymilvus import connections, utility, Collection
import random

# 1. Conectarse a Milvus
connections.connect("default", host="localhost", port="19530")

# 2. Listar todas las colecciones
colecciones = utility.list_collections()
print("📂 Colecciones disponibles en Milvus:")
for c in colecciones:
    print(f" - {c}")

# 3. Para cada colección, mostrar información
for nombre in colecciones:
    print("\n===================================")
    print(f"🔎 Colección: {nombre}")
    col = Collection(nombre)
    
    # Mostrar esquema
    print("📐 Esquema:")
    print(col.schema)
    
    print(f"📊 Cantidad de vectores: {col.num_entities}")
    
    # 4. Traer algunos ejemplos de registros (si existen)
    if col.num_entities > 0:
        try:
            # Buscar el campo primario del esquema
            pk_field = None
            for field in col.schema.fields:
                if field.is_primary:
                    pk_field = field.name
                    break
            # Si no hay campo primario, usar el primer campo
            if not pk_field and col.schema.fields:
                pk_field = col.schema.fields[0].name

            # Usar el campo primario para la consulta
            expr = None
            if pk_field:
                expr = f"{pk_field} >= 0"  # Traer los primeros registros
                output_fields = [pk_field] + [f.name for f in col.schema.fields if f.name != pk_field]
                ejemplos = col.query(
                    expr=expr,
                    output_fields=output_fields,
                    limit=5
                )
                print("🧾 Ejemplos de registros:")
                for e in ejemplos:
                    print(e)
            else:
                print("⚠️ No se pudo determinar un campo para mostrar ejemplos.")
        except Exception as e:
            print(f"⚠️ No se pudieron mostrar ejemplos: {e}")
