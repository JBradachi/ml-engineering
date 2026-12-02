from ultralytics import YOLO
from pathlib import Path
# from sklearn.metrics import classification_report, f1_score

class ClassificadorHierarquico:
    def __init__(self):
        self.classificador_ordem = None
        self.classificador_familia = {
            'Thysanoptera': None, 'Coleoptera': None,
            'Diptera': None, 'Ixodida': None, 'Megaloptera': None, 'Phasmida': None, 'Hymenoptera': None,
            'Psocodea': None, 'Araneae': None, 'Mesostigmata': None, 'Symphyla_order_incertae_sedis': None, 
            'Stylommatophora': None, 'Julida': None, 'Sarcoptiformes': None, 'Siphonaptera': None, 'Isopoda': None,
            'Polydesmida': None, 'Trombidiformes': None, 'Orthoptera': None, 'Dermaptera': None, 'Neuroptera': None, 'Odonata': None,
            'Lepidoptera': None, 'Hemiptera': None, 'Blattodea': None, 'Embioptera': None, 'Mantodea': None, 'Symphypleona': None
        }
    
    def load(self, base_path: str) -> None:
        model_tag = base_path.rstrip("/").split("-")[-1]
        self.classificador_ordem = YOLO(f"{base_path}/yolo-{model_tag}-ordem/weights/best.pt")
        for ordem in self.classificador_familia:
            fam_path = f"{base_path}/yolo-{model_tag}-{ordem}/runs/classify/train/weights/best.pt"
            self.classificador_familia[ordem] = YOLO(fam_path)

    def _resultado(self, classificador, path):
        results = classificador.predict(path, imgsz=224, device=0)
        ordem = results[0].names[results[0].probs.top1]
        confianca = results[0].probs.top1conf
        velocidade = results[0].speed

        confianca_top5 = results[0].probs.top5conf
        nomes = list(map(lambda x: results[0].names[x], results[0].probs.top5))
        top5 = {}
        for i in range(0,5):
            top5[nomes[i]] = confianca_top5[i]
        return ordem, confianca, velocidade, top5

    
    def predict(self, path):
        # retornar top1, top5, speed de cada um
        ordem, confianca_ordem, velocidade, top5 = self._resultado(self.classificador_ordem, path)
        print(f"Ordem inferida: {ordem}, confiança: {confianca_ordem}")
        print(velocidade)

        print("Top 5 Ordem: ")
        for i, (key, value) in enumerate(top5.items()):
            print(f" [{i+1}] | {key} | {value}")

        familia, confianca_familia, velocidade, top5 = self._resultado(self.classificador_familia[ordem], path)
        print(f"Familia inferida: {familia}, confiança: {confianca_familia}")
        print(velocidade)

        print("Top 5 Familia: ")
        for i, (key, value) in enumerate(top5.items()):
            print(f" [{i+1}] | {key} | {value}")

        return {'ordem': 
                    {'nome':ordem, 'confianca':round(confianca_ordem.item(), 4)}, 
                'familia': 
                    {'nome':familia, 'confianca':round(confianca_familia.item(), 4)}
                    }

    def fit():
        pass

    def prepare_data():
        pass

    # def val(self, val_dir: str, split_folder: str = 'val', zero_division=0):
    #     """
    #         Espera a estrutura de pastas:
    #         val_dir/
    #         ├── Coleoptera/
    #         │     └── val/
    #         │         ├── Carabidae/
    #         │         └── Scarabaeidae/
    #         └── Diptera/
    #                 └── val/
    #                     └── Culicidae/
    #     """
    #     val_path = Path(val_dir)

    #     y_true_ordem, y_pred_ordem = [], []
    #     y_true_familia, y_pred_familia = [], []

    #     # Percorre cada pasta de Ordem
    #     for ordem_dir in val_path.iterdir():
    #         if not ordem_dir.is_dir():
    #             continue
    #         ordem_real = ordem_dir.name

    #         # 2. Entra na subpasta 'val' (ex: val_dir/Coleoptera/val)
    #         split_dir = ordem_dir / split_folder
    #         if not split_dir.exists() or not split_dir.is_dir():
    #             continue

    #   # Percorre cada pasta de Família dentro da Ordem
    #         for familia_dir in split_dir.iterdir():
    #             if not familia_dir.is_dir():
    #                 continue
    #             familia_real = familia_dir.name

    #             # Aponta para a subpasta 'val' (ou 'test') dentro da família

    #             # Pega todas as imagens dentro de familia_dir/val/
    #             imagens = [p for p in familia_dir.glob('*') if p.is_file()]
    #             if not imagens:
    #                 continue

    #             # 1. Predição em lote no classificador de ORDEM
    #             res_ordem = self.classificador_ordem.predict(
    #                 source=imagens, verbose=False
    #             )

    #         # Agrupa imagens pela ordem predita para rodar os modelos de família em lote
    #             imagens_por_ordem_predita = {}
    #             for img_path, r_ord in zip(imagens, res_ordem):
    #                 ordem_pred = r_ord.names[r_ord.probs.top1]

    #                 y_true_ordem.append(ordem_real)
    #                 y_pred_ordem.append(ordem_pred)

    #                 imagens_por_ordem_predita.setdefault(ordem_pred, []).append(img_path)

    #         # 2. Predição em lote no classificador de FAMÍLIA correspondente
    #             for ordem_pred, imgs_grupo in imagens_por_ordem_predita.items():
    #                 modelo_fam = self.classificador_familia.get(ordem_pred)

    #                 if modelo_fam is not None:
    #                     res_fam = modelo_fam.predict(source=imgs_grupo, verbose=False)
    #                     for r_fam in res_fam:
    #                         familia_pred = r_fam.names[r_fam.probs.top1]
    #                         y_true_familia.append(familia_real)
    #                         y_pred_familia.append(familia_pred)
    #                 else:
    #                     # Caso a ordem predita não tenha um modelo de família associado
    #                     for _ in imgs_grupo:
    #                         y_true_familia.append(familia_real)
    #                         y_pred_familia.append('SEM_MODELO_FAMILIA')
                            
    #     print('=== RELATÓRIO: ORDEM ===')
    #     print(
    #         classification_report(
    #             y_true_ordem, y_pred_ordem, digits=4, zero_division=zero_division
    #         )
    #     )

    #     print('\n=== RELATÓRIO: FAMÍLIA (PIPELINE HIERÁRQUICO) ===')
    #     print(
    #         classification_report(
    #             y_true_familia,
    #             y_pred_familia,
    #             digits=4,
    #             zero_division=zero_division,
    #         )
    #     )

    #     return {
    #         'f1_ordem_macro': f1_score(
    #             y_true_ordem,
    #             y_pred_ordem,
    #             average='macro',
    #             zero_division=zero_division,
    #         ),
    #         'f1_ordem_weighted': f1_score(
    #             y_true_ordem,
    #             y_pred_ordem,
    #             average='weighted',
    #             zero_division=zero_division,
    #         ),
    #         'f1_familia_macro': f1_score(
    #             y_true_familia,
    #             y_pred_familia,
    #             average='macro',
    #             zero_division=zero_division,
    #         ),
    #         'f1_familia_weighted': f1_score(
    #             y_true_familia,
    #             y_pred_familia,
    #             average='weighted',
    #             zero_division=zero_division,
    #         ),
    #     }
