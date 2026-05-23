import LeanKg.Cli.Main
import LeanKg.Cli.Batch

def main (args : List String) : IO UInt32 :=
  match args with
  | "batch" :: rest => LeanKg.Cli.Batch.runBatch rest args.toArray
  | _               => LeanKg.Cli.main args
