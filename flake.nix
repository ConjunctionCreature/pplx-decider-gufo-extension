{
  description = "gufo f81a286 with the pplx-decider extension";
  inputs.gufo.url = "github:gufo-org/gufo/f81a286ae80d70e1ea15d9e8e03046e206b7d916";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self ];
    };
  };
}
