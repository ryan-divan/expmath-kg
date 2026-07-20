
Breaking changes for lean-kg for various versions (starting from v4.29.0)

# v4.32.0-rc1 

- A new MessageData constructor: `ofOriginiatingSynax : Syntax -> MessageData -> MessageData` 
    - This appears to be a wrapper around MessageData that contains the Syntax for which some
      message is applicable.
    - They seemed to have added this to be able to instruct the builtin linter to ignore errors in
      certain code regions. So it shouldn't change much for lean-kg


