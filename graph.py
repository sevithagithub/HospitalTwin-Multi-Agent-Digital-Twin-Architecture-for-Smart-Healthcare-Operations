class KnowledgeGraph:
    def __init__(self):
        self.nodes = {}
        self.edges = []

    def add_relationship(self, source, relation, target):
        self.nodes[source] = self.nodes.get(source, {"type": "Entity"})
        self.nodes[target] = self.nodes.get(target, {"type": "Entity"})
        self.edges.append({"source": source, "relation": relation, "target": target})

    def seed(self):
        examples = [
            ("Patient:Demo", "HAS_DISEASE", "Disease:Respiratory"),
            ("Disease:Respiratory", "TREATED_IN", "Department:ICU"),
            ("Department:ICU", "SUPERVISED_BY", "Doctor:Demo"),
            ("Disease:Respiratory", "USES", "Medicine:Oxygen"),
            ("Medicine:Oxygen", "GOVERNED_BY", "Guideline:ICU_SOP"),
            ("Department:ICU", "USES", "Equipment:Ventilator"),
            ("Equipment:Ventilator", "REQUIRES", "Resource:ICU_Staff"),
        ]
        for x in examples:
            self.add_relationship(*x)

    def query(self, keyword=None):
        if not self.edges:
            self.seed()
        if not keyword:
            return self.edges
        return [e for e in self.edges if keyword.lower() in str(e).lower()]
