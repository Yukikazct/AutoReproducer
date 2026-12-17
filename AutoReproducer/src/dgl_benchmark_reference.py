"""Pinned tkipf/gcn public Planetoid reference for DGL 1.1.2 citation loaders.

Raw SHA-256 values cover each original gcn/data/ind.<dataset>.<part> blob.
The three mask digests cover the boolean arrays produced by gcn/utils.py in
the benchmark node order (one byte per node). No framework cache is used.
Processed fingerprints are derived by scripts/derive_dgl_benchmark.py for
the native defaults (bidirectional edges, original node order).
"""

REVISION = '39a4089fe72ad9f055ed6fdb9746abdcfebc4d81'
REFERENCE = {
    'cora': {
        'num_nodes': 2708,
        'num_features': 1433, 'num_classes': 7, 'num_edges': 10556,
        'feat_sha256': '1a213087243ca1ee26967d0809d04997d276f0911fe5f8d994f49b3aa873b675',
        # Same pinned binary features, normalized by NumPy 1.26.4's AVX-512 powf.
        'feat_svml_sha256': 'f665a31d59f68feb41da8d96a9b001fd22283bd6901982f1e9ecfc9820211fa4',
        'label_sha256': 'd0018d7ffd314eb25a4904973f2c7eb1b7be135d668de42d453714724f8e9d03',
        'edge_index_sha256': '16f877fb5e5a260a88205571a58ba3391484f48daddd61df7627b2316132e4bb',
        'mask_counts': {'train': 140, 'validation': 500, 'test': 1000},
        'raw_sha256': {
            'allx': '9419ba2f26f5c35243db64aba110e0f35a04851609e0dc5433450676ca6b8543',
            'ally': '2b998f5cc7fedc86e7f97ca2498f47a1ffc1462c29e2d578b23bf3f62b6e7d71',
            'graph': '58f13302f39dde8852dad6fe6d15b89b077b6d7f837626bce671ef80344b383d',
            'test.index': '297ce89af2b51a6a194181c7dbe1796c6a1cf9cd9349a88383b1b1e227867875',
            'tx': 'b9afbaa4a400df991f6f02ef677e1e44da55ffc04801fd02f9e673987829226a',
            'ty': '41f5ac76596a1699cc33f53084a2419e92961c42bb75f36fc38e616d348532ad',
            'x': '23cfa55d91c6f624233f5eb7b6e3f141f1bd2b2ae39608a63cf5d084bb27baab',
            'y': '94465c14eb53e04ca262198dcbb2521ee8af60fb3f3d546cd6ca24a511b0e7d1',
        },
        'mask_sha256': {
            'train_mask': 'b211325c561d6f73f978a4b0f3d44571c58eb70ca55a2aa27b9d4988344476c1',
            'val_mask': '96c8f5dc197fc3c014b3d655f1c28d0d276221e867ca01d64f74edb39cfb7173',
            'test_mask': 'ec05c123cc125ff38ad3963cba5d85415a2e7b125dc68064bbf65fb0661644e6',
        },
    },
    'citeseer': {
        'num_nodes': 3327,
        'num_features': 3703, 'num_classes': 6, 'num_edges': 9228,
        'feat_sha256': 'd00c6fd7410af29646fb4678926e72ece1ef8a9a910b09d100ca0db4abfcb849',
        'label_sha256': '448f8c04e02516b2784cfd3c5d82049f84ea77d6ef94c65ee19f8ea8b792b0fa',
        'edge_index_sha256': 'b196548076b6b03029db7ead198e2254794d65d3bb7274681e47ebe2aa060d14',
        'mask_counts': {'train': 120, 'validation': 500, 'test': 1000},
        'raw_sha256': {
            'allx': '2ac30345d95c9ec933a817ee0bdd6a5f077f8c184a20e696910192d534414668',
            'ally': 'f704b2d986dde6c2669934de1f3ae5696a6cf9455c0f6b2646a2d135ea0a1c95',
            'graph': 'd79a4ef9d3e7169aee8946145f6b7306e35bc79bffad26346cfb94e10e9912a7',
            'test.index': '2af990671580b6b2df5d158d1038f8292e30c9cd821b5453f399659b25b723d4',
            'tx': '539a8906a2da97628d212f2fdd668c109a8b3f0d36574b59e5d3fd5b5303da21',
            'ty': '55e5bd1ba1e733a04598753ad1a8d57957f4b8f89e74519f41f4f4938767e4ce',
            'x': 'd20de19150741e555de0ed037195630fc194114ebc7fd72ced62810148aa22f6',
            'y': '8ba87e515d8e3ee3cf52f6d2c5b86aa73f11ecad825a808455209ec26cd54924',
        },
        'mask_sha256': {
            'train_mask': '8efce52f9800be63f1ac0858b52958bbdde930d20ce5a0b4e5431c13a7d16eab',
            'val_mask': 'b11b25e3892ac2656e35555f2ea1ddcbccba18f2f1233baffbfdaacf3a7fda63',
            'test_mask': 'e5f2dd697aa940453faf3ca12682f7ddb7da9a7b011e141672be2b230889b30a',
        },
    },
    'pubmed': {
        'num_nodes': 19717,
        'num_features': 500, 'num_classes': 3, 'num_edges': 88651,
        'feat_sha256': 'c98b821f5ca37216940c9127411bc60eea9c95379a41d7c9b24bcc8a7347d623',
        'label_sha256': '973a30d7c0567fe67fb9026058f1105859f87d44981b7b88992d648877d174c7',
        'edge_index_sha256': 'e6c1d0cdb6742fff2fe53d912b33fef6d3680fab451c2943e10d203563e36971',
        'mask_counts': {'train': 60, 'validation': 500, 'test': 1000},
        'raw_sha256': {
            'allx': '508e538e2abdccdd54c4d3e9f49d638b4af7107d85845f66ddea5a5152658b7e',
            'ally': '0c37bbe3b5014ec365e9d393cf4791925e5ed94fb194305d74f064a8d7b50f0e',
            'graph': '5b89f0036ca22909471f1e6558eb42fa06e0c730a577bde5b058b40638f81dc9',
            'test.index': 'b101d421688bbaecbd82e8a18f1e282378d6830f3a37666f28ebc47f844341b5',
            'tx': '4eb5f5d0f30f26497eb0ac6ac9719d09c67e284f1ed0385c93f3ef27a671da3d',
            'ty': 'ee2e0d4819d9fbcc403689c3bf2e49face401b605932f093bc58ab6461130fdd',
            'x': 'fbe9cb5c47200d1b7769a26e579be3b7130b556831f9d850e77c4c74f2599b33',
            'y': 'e6c807633307a07ed659249006536a147c7999c797f11a2560752990181b41b3',
        },
        'mask_sha256': {
            'train_mask': 'c212c436a88f7ca1f236f4e98a2ce1070e4a7e1bdf1d9f8e3899ee8d0aa8b429',
            'val_mask': '71f6cee77418b9ccab03e3c6a04a71f1fe0c07007ba3f006589bdda856de0b8b',
            'test_mask': 'fd659d892af41768c740746a0ecccdb3984e5277939e9264588b5f6efb4d5385',
        },
    },
}
